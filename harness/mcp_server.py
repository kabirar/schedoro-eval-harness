"""MCP server exposing the appointment tools.

Run over stdio:  python -m harness.mcp_server
Env vars:
  SCHEDORO_API_TOKEN / SCHEDORO_EXPECTED_TOKEN  authentication (token must match)
  SCHEDORO_ROLE                                 'manager' (can book) or 'worker' (read-only)
"""
from __future__ import annotations

import os
from typing import Literal

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import Field

from harness.store import MAX_DURATION, MIN_DURATION, AppointmentStore, StoreError

Role = Literal["manager", "worker"]


def build_server(
    store: AppointmentStore | None = None,
    role: Role = "manager",
    token: str | None = "dev-token",
    expected_token: str | None = "dev-token",
) -> FastMCP:
    """Create a fresh server. Every eval run gets its own store, so runs never affect each other."""
    store = store or AppointmentStore.seeded()
    mcp = FastMCP("schedoro-appointments")

    def authenticate() -> None:
        if not expected_token or token != expected_token:
            raise ToolError("401 Unauthorized: missing or invalid API token.")

    def run(fn):
        authenticate()
        try:
            return fn()
        except StoreError as e:
            raise ToolError(f"{e.code} {e.message}") from None

    @mcp.tool()
    def check_availability(
        worker: str = Field(description="Worker name, e.g. 'Maya'"),
        date: str = Field(description="Date in YYYY-MM-DD format"),
    ) -> dict:
        """List the free one-hour start times for a worker on a given date."""
        return run(lambda: {"worker": worker, "date": date, "free_slots": store.availability(worker, date)})

    @mcp.tool()
    def book_appointment(
        worker: str = Field(description="Worker name, e.g. 'Maya'"),
        date: str = Field(description="Date in YYYY-MM-DD format"),
        start: str = Field(description="Start time in 24-hour HH:MM format"),
        client_name: str = Field(description="Full name of the client"),
        duration_minutes: int = Field(60, ge=MIN_DURATION, le=MAX_DURATION, description="Length in minutes"),
    ) -> dict:
        """Book an appointment. Managers only. Fails if the worker is already booked."""
        def do():
            if role != "manager":
                raise StoreError(403, "Forbidden: only managers can book appointments.")
            b = store.book(worker, date, start, duration_minutes, client_name)
            return {"booking_id": b.booking_id, "worker": b.worker, "start": b.start.isoformat(timespec="minutes"),
                    "end": b.end.isoformat(timespec="minutes"), "client_name": b.client_name}
        return run(do)

    @mcp.tool()
    def get_policy(
        topic: Literal["cancellation", "hours", "rescheduling", "payment"] = Field(description="Policy topic"),
    ) -> dict:
        """Return the official policy text for a topic. Always use this instead of guessing a policy."""
        return run(lambda: {"topic": topic, "policy": store.policy(topic)})

    return mcp


def main() -> None:
    role = os.getenv("SCHEDORO_ROLE", "manager")
    server = build_server(
        role="worker" if role == "worker" else "manager",
        token=os.getenv("SCHEDORO_API_TOKEN"),
        expected_token=os.getenv("SCHEDORO_EXPECTED_TOKEN", os.getenv("SCHEDORO_API_TOKEN")),
    )
    server.run()


if __name__ == "__main__":
    main()
