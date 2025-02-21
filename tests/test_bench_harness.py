"""Bench harness tests that avoid touching a real server."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from src.bench.run_bench import _load_queries, _run_one_engine
from src.client.rag_client import RagClient, RagRequest


def _stream_bytes(chunks: list[str]) -> httpx.Response:
    def _emit():
        for c in chunks:
            payload = {"choices": [{"delta": {"content": c}}]}
            yield f"data: {json.dumps(payload)}\n\n".encode()
        yield b"data: [DONE]\n\n"

    return httpx.Response(200, stream=_emit(), headers={"content-type": "text/event-stream"})


def test_load_queries_reads_jsonl(tmp_path):
    p = tmp_path / "q.jsonl"
    p.write_text(
        '{"id":"a","question":"?","docs":[{"idx":1,"title":"x","text":"y"}]}\n'
        '{"id":"b","question":"??","docs":[]}\n',
        encoding="utf-8",
    )
    reqs = _load_queries(p)
    assert len(reqs) == 2
    assert reqs[0].id == "a"
    assert reqs[1].docs == []


def test_load_queries_rejects_empty(tmp_path):
    p = tmp_path / "empty.jsonl"
    p.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        _load_queries(p)


@pytest.mark.asyncio
async def test_run_one_engine_short_measurement():
    """Smoke: 3 workers, 1s warmup + 1s measurement against a mock."""

    def handler(request: httpx.Request) -> httpx.Response:
        return _stream_bytes(["ok"])

    class _MockRagClient(RagClient):
        def __init__(self, transport):
            super().__init__(base_url="http://mock", model="qwen")
            self._transport = transport

        async def ask(self, client, req, max_tokens=256, temperature=0.0):
            # override to use our transport regardless of the caller's client
            async with httpx.AsyncClient(transport=self._transport) as h:
                return await super().ask(h, req, max_tokens=max_tokens, temperature=temperature)

    transport = httpx.MockTransport(handler)
    client = _MockRagClient(transport)
    queries = [RagRequest(id="q", question="?", docs=[{"idx": 1, "title": "x", "text": "y"}])]
    results, wall = await _run_one_engine(
        "mock",
        client,
        queries,
        concurrency=3,
        warmup_sec=1,
        duration_sec=1,
        max_tokens=8,
        temperature=0.0,
    )
    assert wall <= 1.5
    # 3 workers hitting an instant mock should get a lot of requests
    # through in one second. Assert it is at least > 0 to prove wiring.
    assert len(results) > 0
    assert all(r.ok for r in results)
