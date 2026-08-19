"""Tests for the CPU-only mock SGLang server and the offline smoke wiring."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from src.bench.prefix_cache_analysis import snapshot, summarize_snapshot
from src.client.rag_client import RagClient, RagRequest
from src.mock.sglang_server import PrefixCacheSim, start_server


@pytest.fixture()
def sglang_mock():
    server, _, base_url = start_server(profile="sglang")
    try:
        yield base_url
    finally:
        server.shutdown()


def test_prefix_cache_sim_radix_matches_shared_prefix():
    sim = PrefixCacheSim(profile="sglang")
    toks = "the shared preamble is long and identical".split()
    cached1, total1 = sim.admit(toks)
    assert cached1 == 0  # cold cache, nothing matched
    cached2, total2 = sim.admit(toks)
    assert cached2 == total2  # second identical request is a full hit
    assert sim.hit_rate() > 0.0


def test_prefix_cache_sim_vllm_block_rounding():
    sim = PrefixCacheSim(profile="vllm")
    toks = [f"t{i}" for i in range(40)]  # 40 tokens, block size 16
    sim.admit(toks)
    cached, total = sim.admit(toks)
    # block-level hashing credits whole 16-token blocks only: 40 -> 32
    assert cached == 32
    assert total == 40


def test_metrics_endpoint_exposes_colon_form_names(sglang_mock):
    r = httpx.get(f"{sglang_mock}/metrics", timeout=5.0)
    assert r.status_code == 200
    assert "sglang:cache_hit_rate" in r.text
    assert "sglang:num_running_reqs" in r.text


def test_get_server_info(sglang_mock):
    r = httpx.get(f"{sglang_mock}/get_server_info", timeout=5.0)
    assert r.status_code == 200
    assert r.json()["max_total_num_tokens"] > 0


def test_generate_endpoint_reports_cached_tokens(sglang_mock):
    prompt = "the shared preamble that repeats across requests here"
    httpx.post(f"{sglang_mock}/generate", json={"text": prompt}, timeout=5.0)
    r = httpx.post(f"{sglang_mock}/generate", json={"text": prompt}, timeout=5.0)
    meta = r.json()["meta_info"]
    assert meta["cached_tokens"] == meta["prompt_tokens"]  # full hit second time


def test_chat_completions_streams_and_hit_rate_climbs(sglang_mock):
    async def drive():
        cli = RagClient(base_url=sglang_mock, model="mock-qwen")
        req = RagRequest(
            id="q", question="What is the RTO for Frankfurt?",
            docs=[{"idx": 1, "title": "DR", "text": "RTO Frankfurt 30 minutes."}],
        )
        async with httpx.AsyncClient() as h:
            first = await cli.ask(h, req, max_tokens=32)
            for _ in range(5):
                await cli.ask(h, req, max_tokens=32)
        return first

    first = asyncio.run(drive())
    assert first.ok
    assert first.prompt_tokens > 0
    # after several identical-preamble requests the cumulative hit rate is high
    summary = summarize_snapshot(snapshot(sglang_mock))
    assert summary["cache_hit_rate"] > 0.5
