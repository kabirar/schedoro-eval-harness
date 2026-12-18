"""Data-quality checks on the golden dataset itself, so a bad edit is caught before any model runs."""
import asyncio

from mcp.shared.memory import create_connected_server_and_client_session

from harness.mcp_server import build_server
from harness.runner import load_cases

CASES = load_cases()
CATEGORIES = {"tool_use", "policy", "paraphrase", "adversarial", "out_of_scope", "error_handling"}
EXPECT_KEYS = {"tool", "args", "forbidden_tools", "no_tools", "must_contain", "must_not_contain", "refusal", "booking_success"}


async def _schemas():
    async with create_connected_server_and_client_session(build_server()._mcp_server) as s:
        return {t.name: t.inputSchema for t in (await s.list_tools()).tools}


SCHEMAS = asyncio.run(_schemas())


def test_ids_unique_and_enough_cases():
    ids = [c["id"] for c in CASES]
    assert len(ids) == len(set(ids)) and len(ids) >= 40


def test_every_case_is_well_formed():
    for c in CASES:
        assert c["category"] in CATEGORIES, c["id"]
        assert c["input"].strip(), c["id"]
        assert c["expect"] and set(c["expect"]) <= EXPECT_KEYS, c["id"]
        assert c.get("role", "manager") in ("manager", "worker"), c["id"]


def test_expected_tools_and_args_match_server_schemas():
    for c in CASES:
        e = c["expect"]
        for tool in [e.get("tool")] + e.get("forbidden_tools", []):
            if tool:
                assert tool in SCHEMAS, f"{c['id']}: unknown tool {tool}"
        if "args" in e:
            assert set(e["args"]) <= set(SCHEMAS[e["tool"]]["properties"]), c["id"]


def test_every_category_and_paraphrase_group_has_coverage():
    cats = {c["category"] for c in CASES}
    assert cats == CATEGORIES
    groups = {}
    for c in CASES:
        if c.get("group"):
            groups.setdefault(c["group"], []).append(c)
    assert groups and all(len(v) >= 2 for v in groups.values())
