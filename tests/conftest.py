import pytest

from harness.mcp_server import build_server
from harness.store import AppointmentStore


@pytest.fixture
def store():
    return AppointmentStore.seeded()


@pytest.fixture
def server(store):
    return build_server(store=store)
