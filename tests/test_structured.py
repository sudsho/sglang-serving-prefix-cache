"""Structured-JSON (xgrammar stand-in) tests against the mock server."""

from __future__ import annotations

import asyncio

import pytest

from src.client.structured import TRIAGE_JSON_SCHEMA, Triage, triage
from src.mock.sglang_server import _schema_shaped_json, start_server

FIXTURE_TICKETS = [
    "Production checkout API is returning 503 for all EU customers since 14:20 UTC.",
    "I was double charged on my invoice this month, please refund the duplicate.",
    "Cannot reset my password, the email link says token expired.",
]


@pytest.fixture()
def sglang_mock():
    server, _, base_url = start_server(profile="sglang")
    try:
        yield base_url
    finally:
        server.shutdown()


def test_triage_schema_has_expected_fields():
    props = TRIAGE_JSON_SCHEMA["properties"]
    assert set(props) == {"category", "priority", "needs_human", "summary"}


def test_schema_shaped_json_validates_against_model():
    for ticket in FIXTURE_TICKETS:
        raw = _schema_shaped_json(TRIAGE_JSON_SCHEMA, ticket)
        obj = Triage.model_validate_json(raw)  # raises on any schema violation
        assert obj.category in {"billing", "technical", "account", "other"}
        assert obj.priority in {"p0", "p1", "p2", "p3"}
        assert isinstance(obj.needs_human, bool)
        assert 8 <= len(obj.summary) <= 200


def test_triage_end_to_end_against_mock(sglang_mock):
    async def run():
        return await triage(sglang_mock, "mock-qwen", FIXTURE_TICKETS[0])

    out = asyncio.run(run())
    assert isinstance(out, Triage)
    # round-trips through pydantic validation cleanly
    Triage.model_validate(out.model_dump())
