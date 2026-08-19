"""Tests for the RAG client with a mocked async transport."""

from __future__ import annotations

import json

import httpx
import pytest

from src.client.rag_client import RagClient, RagRequest, build_messages, load_preamble


class _AsyncByteStream(httpx.AsyncByteStream):
    """An httpx async stream backed by a list of byte chunks.

    The RAG client uses an AsyncClient, and httpx's send path asserts the mock
    response carries an AsyncByteStream (a plain sync generator trips
    `assert isinstance(response.stream, AsyncByteStream)`), so the mock must be
    genuinely async to exercise the streaming code path.
    """

    def __init__(self, parts: list[bytes]) -> None:
        self._parts = parts

    async def __aiter__(self):
        for p in self._parts:
            yield p


def _mock_stream_response(chunks: list[str]) -> httpx.Response:
    parts: list[bytes] = []
    for c in chunks:
        payload = {"choices": [{"delta": {"content": c}}]}
        parts.append(f"data: {json.dumps(payload)}\n\n".encode())
    # final chunk with usage, then [DONE]
    usage = {"choices": [{"delta": {}}], "usage": {"prompt_tokens": 3800, "completion_tokens": 42}}
    parts.append(f"data: {json.dumps(usage)}\n\n".encode())
    parts.append(b"data: [DONE]\n\n")
    return httpx.Response(
        200, stream=_AsyncByteStream(parts), headers={"content-type": "text/event-stream"}
    )


def test_build_messages_puts_query_last():
    sys_prompt, few_shots = load_preamble()
    req = RagRequest(id="t1", question="what?", docs=[{"idx": 1, "title": "d", "text": "yes"}])
    msgs = build_messages(sys_prompt, few_shots, req)
    assert msgs[0]["role"] == "system"
    # every varying-per-request bit must sit at the very end so the prefix
    # cache can match everything before it.
    assert msgs[-1]["role"] == "user"
    assert "what?" in msgs[-1]["content"]
    # sanity: no accidental duplication of the last user question anywhere earlier
    for m in msgs[:-1]:
        assert "what?" not in m["content"]


def test_build_messages_stable_shape_across_calls():
    sys_prompt, few_shots = load_preamble()
    req_a = RagRequest(id="a", question="qa", docs=[{"idx": 1, "title": "x", "text": "y"}])
    req_b = RagRequest(id="b", question="qb", docs=[{"idx": 1, "title": "x", "text": "y"}])
    ma = build_messages(sys_prompt, few_shots, req_a)
    mb = build_messages(sys_prompt, few_shots, req_b)
    # all messages except the final user turn should be byte-identical, so
    # the tokenized prefix is identical, so the cache hits.
    assert ma[:-1] == mb[:-1]


@pytest.mark.asyncio
async def test_rag_client_streams_and_measures_ttft():
    def handler(request: httpx.Request) -> httpx.Response:
        return _mock_stream_response(["hello ", "world"])

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as h:
        cli = RagClient(base_url="http://mock", model="qwen")
        req = RagRequest(id="t1", question="hi", docs=[{"idx": 1, "title": "d", "text": "y"}])
        res = await cli.ask(h, req)
    assert res.ok
    assert res.text == "hello world"
    assert res.prompt_tokens == 3800
    assert res.completion_tokens == 42
    assert res.ttft_ms >= 0.0
    assert res.total_ms >= res.ttft_ms


@pytest.mark.asyncio
async def test_rag_client_surfaces_transport_errors():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="oops")

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as h:
        cli = RagClient(base_url="http://mock", model="qwen")
        req = RagRequest(id="t2", question="hi", docs=[])
        res = await cli.ask(h, req)
    assert not res.ok
    assert res.error is not None
