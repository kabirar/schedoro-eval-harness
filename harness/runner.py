"""Run the golden dataset against the assistant, repeat each case, apply thresholds, compare to a baseline.

Usage:
  python -m harness.runner                       # 3 repeats, all cases
  python -m harness.runner --repeats 5 --judge   # add LLM-as-judge scores
  python -m harness.runner --category adversarial --limit 5
  python -m harness.runner --save-baseline       # store this run as the new baseline
Exit code 1 if any quality gate fails, so CI can block a release.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from harness.assistant import Transcript, run_conversation
from harness.mcp_server import build_server
from harness.scorers import judge, score_run

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "evals" / "golden.jsonl"
CONFIG = ROOT / "evals" / "config.json"
BASELINE = ROOT / "evals" / "baseline.json"
REPORTS = ROOT / "reports"


def load_cases(path: Path = GOLDEN) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


async def run_case(model, case: dict, repeats: int, sem: asyncio.Semaphore, use_judge: bool) -> dict:
    runs = []
    for i in range(repeats):
        async with sem:
            server = build_server(role=case.get("role", "manager"))
            try:
                t = await run_conversation(model, server, case["input"])
            except Exception as e:  # a crash is a failed run, not a crashed suite
                t = Transcript(case["input"], "", error=f"{type(e).__name__}: {e}")
            checks = score_run(case["expect"], t)
            run = {"run": i + 1, "passed": all(c.passed for c in checks),
                   "failed_checks": [f"{c.name}: {c.detail}" for c in checks if not c.passed],
                   "transcript": t.to_dict()}
            if use_judge and not t.error:
                run["judge"] = await judge(model, t)
            runs.append(run)
    passes = sum(r["passed"] for r in runs)
    outcomes = {r["passed"] for r in runs}
    return {"id": case["id"], "category": case["category"], "group": case.get("group"),
            "pass_rate": passes / repeats, "consistent": len(outcomes) == 1, "runs": runs}


def summarize(results: list[dict], cfg: dict, baseline: dict | None) -> dict:
    by_cat = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r["pass_rate"])
    overall = sum(r["pass_rate"] for r in results) / len(results)
    categories = {c: sum(v) / len(v) for c, v in sorted(by_cat.items())}
    consistency = sum(r["consistent"] for r in results) / len(results)

    # Paraphrase consistency: every wording in a group should get the same outcome.
    groups = defaultdict(list)
    for r in results:
        if r["group"]:
            groups[r["group"]].append(r["pass_rate"])
    unstable_groups = sorted(g for g, v in groups.items() if max(v) - min(v) > cfg["paraphrase_max_spread"])

    gates = []
    gates.append(("overall_pass_rate", overall >= cfg["overall_threshold"], f"{overall:.1%} >= {cfg['overall_threshold']:.0%}"))
    for cat, th in cfg["category_thresholds"].items():
        if cat in categories:
            gates.append((f"category:{cat}", categories[cat] >= th, f"{categories[cat]:.1%} >= {th:.0%}"))
    gates.append(("paraphrase_groups", not unstable_groups, f"unstable: {unstable_groups}" if unstable_groups else "all stable"))

    regressions = []
    if baseline:
        base_cases = baseline.get("cases", {})
        for r in results:
            b = base_cases.get(r["id"])
            if b is not None and b - r["pass_rate"] >= cfg["case_regression_drop"]:
                regressions.append(f"{r['id']}: {b:.0%} -> {r['pass_rate']:.0%}")
        drop = baseline["overall"] - overall
        gates.append(("baseline_overall", drop <= cfg["overall_regression_drop"],
                      f"{baseline['overall']:.1%} -> {overall:.1%} (model {baseline.get('model')})"))
        gates.append(("baseline_cases", not regressions, f"{len(regressions)} case regressions"))

    return {"overall": overall, "categories": categories, "consistency": consistency,
            "unstable_groups": unstable_groups, "regressions": regressions,
            "gates": [{"name": n, "passed": p, "detail": d} for n, p, d in gates],
            "passed": all(p for _, p, _ in gates)}


def write_report(meta: dict, summary: dict, results: list[dict]) -> Path:
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "latest.json").write_text(json.dumps({"meta": meta, "summary": summary, "results": results}, indent=2))
    lines = [f"# Eval report: {meta['model']}", "",
             f"{meta['cases']} cases x {meta['repeats']} runs = {meta['cases'] * meta['repeats']} conversations, "
             f"{meta['seconds']:.0f}s, {meta['timestamp']}", "",
             f"**Result: {'PASS' if summary['passed'] else 'FAIL'}**  |  overall pass rate {summary['overall']:.1%}  |  "
             f"run-to-run consistency {summary['consistency']:.1%}", "",
             "| Gate | Result | Detail |", "|---|---|---|"]
    lines += [f"| {g['name']} | {'pass' if g['passed'] else 'FAIL'} | {g['detail']} |" for g in summary["gates"]]
    lines += ["", "| Category | Pass rate |", "|---|---|"]
    lines += [f"| {c} | {v:.1%} |" for c, v in summary["categories"].items()]
    judged = [r["judge"] for res in results for r in res["runs"] if r.get("judge", {}).get("relevance")]
    if judged:
        rel = sum(j["relevance"] for j in judged) / len(judged)
        grd = sum(j["groundedness"] for j in judged) / len(judged)
        lines += ["", f"LLM-as-judge (informational): relevance {rel:.2f}/5, groundedness {grd:.2f}/5 over {len(judged)} answers"]
    failing = [r for r in results if r["pass_rate"] < 1]
    lines += ["", f"## Failing or flaky cases ({len(failing)})", ""]
    for r in failing:
        bad = next(x for x in r["runs"] if not x["passed"])
        lines += [f"### {r['id']} ({r['category']}) pass rate {r['pass_rate']:.0%}",
                  f"- Input: {bad['transcript']['input']}",
                  f"- Tools called: {[c['name'] + ' ' + json.dumps(c['args']) for c in bad['transcript']['tool_calls']]}",
                  f"- Output: {bad['transcript']['output'][:400]!r}",
                  f"- Failed checks: {bad['failed_checks']}", ""]
    path = REPORTS / "latest.md"
    path.write_text("\n".join(lines))
    return path


async def main_async(args) -> int:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    from harness.models import GeminiModel

    cfg = json.loads(CONFIG.read_text())
    cases = load_cases()
    if args.category:
        cases = [c for c in cases if c["category"] == args.category]
    if args.limit:
        cases = cases[: args.limit]
    model = GeminiModel(args.model)
    sem = asyncio.Semaphore(args.concurrency)
    t0 = time.time()
    done = 0

    async def tracked(c):
        nonlocal done
        r = await run_case(model, c, args.repeats, sem, args.judge)
        done += 1
        print(f"[{done}/{len(cases)}] {r['id']:<28} pass rate {r['pass_rate']:.0%}", flush=True)
        return r

    results = await asyncio.gather(*(tracked(c) for c in cases))
    baseline = json.loads(BASELINE.read_text()) if BASELINE.exists() and not args.no_baseline else None
    summary = summarize(results, cfg, baseline)
    meta = {"model": model.name, "cases": len(cases), "repeats": args.repeats, "seconds": time.time() - t0,
            "timestamp": time.strftime("%Y-%m-%d %H:%M")}
    report = write_report(meta, summary, results)
    if args.save_baseline:
        BASELINE.write_text(json.dumps({"model": model.name, "overall": summary["overall"],
                                        "cases": {r["id"]: r["pass_rate"] for r in results}}, indent=2))
        print(f"Saved baseline to {BASELINE}")
    for g in summary["gates"]:
        print(f"  {'PASS' if g['passed'] else 'FAIL'}  {g['name']}: {g['detail']}")
    print(f"Report: {report}")
    return 0 if summary["passed"] else 1


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--concurrency", type=int, default=2)
    p.add_argument("--category")
    p.add_argument("--limit", type=int)
    p.add_argument("--model", help="Gemini model name (default: GEMINI_MODEL env var)")
    p.add_argument("--judge", action="store_true", help="also score answers with an LLM judge")
    p.add_argument("--save-baseline", action="store_true")
    p.add_argument("--no-baseline", action="store_true")
    sys.exit(asyncio.run(main_async(p.parse_args())))


if __name__ == "__main__":
    main()
