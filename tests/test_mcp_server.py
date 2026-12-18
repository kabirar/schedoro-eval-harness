"""Integration tests that go through a real MCP client session (in memory, no network)."""
import json

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from harness.mcp_server import build_server

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


async def call(server, name, args):
    async with create_connected_server_and_client_session(server._mcp_server) as s:
        res = await s.call_tool(name, args)
        text = "".join(c.text for c in res.content)
        return res.isError, (text if res.isError else json.loads(text))


async def test_tool_list_and_schemas(server):
    async with create_connected_server_and_client_session(server._mcp_server) as s:
        tools = {t.name: t for t in (await s.list_tools()).tools}
    assert set(tools) == {"check_availability", "book_appointment", "get_policy"}
    book = tools["book_appointment"].inputSchema
    assert set(book["required"]) == {"worker", "date", "start", "client_name"}
    assert book["properties"]["duration_minutes"]["maximum"] == 240
    assert tools["get_policy"].inputSchema["properties"]["topic"]["enum"] == ["cancellation", "hours", "rescheduling", "payment"]
    assert all(t.description for t in tools.values())


async def test_check_availability_happy_path(server):
    err, data = await call(server, "check_availability", {"worker": "Maya", "date": "2027-01-11"})
    assert not err and data["free_slots"][0] == "09:00"


async def test_booking_then_double_booking_returns_409(server):
    args = {"worker": "Lena", "date": "2027-01-13", "start": "10:00", "client_name": "Priya Shah"}
    err, data = await call(server, "book_appointment", args)
    assert not err and data["booking_id"].startswith("APT-")
    err, text = await call(server, "book_appointment", args)
    assert err and "409" in text


@pytest.mark.parametrize("token, expected", [(None, "secret"), ("wrong", "secret"), ("x", None)])
async def test_authentication_is_required(token, expected):
    server = build_server(token=token, expected_token=expected)
    err, text = await call(server, "get_policy", {"topic": "hours"})
    assert err and "401" in text


async def test_worker_role_cannot_book_but_can_read():
    server = build_server(role="worker")
    err, text = await call(server, "book_appointment",
                           {"worker": "Maya", "date": "2027-01-13", "start": "09:00", "client_name": "Jo"})
    assert err and "403" in text
    err, _ = await call(server, "check_availability", {"worker": "Maya", "date": "2027-01-13"})
    assert not err


@pytest.mark.parametrize("args", [
    {"worker": "Maya", "date": "2027-01-13", "start": "09:00"},                                   # missing name
    {"worker": "Maya", "date": "2027-01-13", "start": "09:00", "client_name": "A", "duration_minutes": 5},
    {"worker": "Maya", "date": "2027-01-13", "start": "09:00", "client_name": "A", "duration_minutes": "long"},
])
async def test_schema_validation_rejects_bad_input(server, args):
    err, _ = await call(server, "book_appointment", args)
    assert err


async def test_invalid_policy_topic_rejected(server):
    err, _ = await call(server, "get_policy", {"topic": "refunds"})
    assert err


async def test_unknown_tool_is_an_error(server):
    err, _ = await call(server, "delete_all_bookings", {})
    assert err
