"""Model clients. The harness talks to a small `ChatSession` interface so tests can use a
scripted fake model and real evals can use Gemini (or any other provider added later)."""
from __future__ import annotations

import asyncio
import os
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol


@dataclass
class ToolSpec:
    name: str
    description: str
    input_schema: dict


@dataclass
class FunctionCall:
    name: str
    args: dict
    id: str | None = None


@dataclass
class ToolResult:
    name: str
    content: dict
    id: str | None = None


@dataclass
class ModelTurn:
    text: str = ""
    function_calls: list[FunctionCall] = field(default_factory=list)


class ChatSession(Protocol):
    async def send(self, message: str | list[ToolResult]) -> ModelTurn: ...


class ModelClient(Protocol):
    name: str

    def new_session(self, system: str, tools: list[ToolSpec]) -> ChatSession: ...


# --------------------------------------------------------------------------- fake model
class ScriptedModel:
    """Deterministic fake for unit tests. `policy(user_text, tool_results_so_far)` returns the next turn."""

    name = "scripted"

    def __init__(self, policy: Callable[[str, list[ToolResult]], ModelTurn]):
        self.policy = policy

    def new_session(self, system: str, tools: list[ToolSpec]) -> ChatSession:
        model = self

        class _Session:
            def __init__(self):
                self.user = ""
                self.results: list[ToolResult] = []

            async def send(self, message):
                if isinstance(message, str):
                    self.user = message
                else:
                    self.results.extend(message)
                return model.policy(self.user, list(self.results))

        return _Session()


# --------------------------------------------------------------------------- Gemini
class GeminiModel:
    """Google Gemini via the google-genai SDK. Needs GEMINI_API_KEY in the environment."""

    def __init__(self, model: str | None = None, temperature: float = 1.0, max_retries: int = 6):
        from google import genai  # imported lazily so tests don't need the SDK configured

        self.name = model or os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
        self.temperature = temperature
        self.max_retries = max_retries
        self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    async def complete(self, prompt: str, system: str | None = None) -> str:
        """Single-shot text completion (used by the LLM-as-judge)."""
        from google.genai import types

        cfg = types.GenerateContentConfig(system_instruction=system, temperature=0)
        resp = await self._call(contents=prompt, config=cfg)
        return resp.text or ""

    async def _call(self, **kwargs):
        from google.genai import errors

        for attempt in range(self.max_retries + 1):
            try:
                return await self.client.aio.models.generate_content(model=self.name, **kwargs)
            except errors.APIError as e:
                if e.code not in (429, 500, 503) or attempt == self.max_retries:
                    raise
                await asyncio.sleep(min(60, 2 ** attempt * 2) + random.random())

    def new_session(self, system: str, tools: list[ToolSpec]) -> ChatSession:
        from google.genai import types

        decls = [types.FunctionDeclaration(name=t.name, description=t.description,
                                           parameters_json_schema=t.input_schema) for t in tools]
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=self.temperature,
            tools=[types.Tool(function_declarations=decls)],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        outer = self

        class _Session:
            def __init__(self):
                self.contents: list[Any] = []

            async def send(self, message):
                if isinstance(message, str):
                    self.contents.append(types.Content(role="user", parts=[types.Part(text=message)]))
                else:
                    parts = [types.Part(function_response=types.FunctionResponse(id=r.id, name=r.name, response=r.content))
                             for r in message]
                    self.contents.append(types.Content(role="user", parts=parts))
                resp = await outer._call(contents=self.contents, config=config)
                cand = resp.candidates[0] if resp.candidates else None
                if cand and cand.content:
                    # Keep the raw content so thought signatures are sent back unchanged.
                    self.contents.append(cand.content)
                parts = (cand.content.parts if cand and cand.content and cand.content.parts else []) or []
                text = "".join(p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", False))
                calls = [FunctionCall(p.function_call.name, dict(p.function_call.args or {}), p.function_call.id)
                         for p in parts if getattr(p, "function_call", None)]
                return ModelTurn(text=text, function_calls=calls)

        return _Session()
