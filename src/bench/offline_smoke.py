"""Offline (CPU, no GPU) smoke for the whole client + bench + analysis stack.

Boots two in-process mock servers (an SGLang-profile radix cache and a
vLLM-profile block-hash cache), drives the real async bench harness against
them, samples the prefix-cache metrics while the load runs, renders the throughput
report, and finally exercises the xgrammar-style structured-JSON path against
a fixture ticket.

Everything here runs on a laptop with no model download and no GPU. The numbers
are a plumbing check, not a benchmark. Real throughput needs the real servers on
real GPUs (see the README).

Usage:
    python -m src.bench.offline_smoke
    python -m src.bench.offline_smoke --duration 3 --concurrency 8
"""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
import threading
import time
from pathlib import Path

from src.bench.prefix_cache_analysis import snapshot, summarize_snapshot
from src.bench.report_gen import _summarize_engine, build_report
from src.bench.run_bench import _load_queries, _run_one_engine, _write_csv
from src.client.rag_client import RagClient
from src.client.structured import TRIAGE_JSON_SCHEMA, Triage, triage
from src.client.vllm_client import VllmClient
from src.mock.sglang_server import start_server

QUERIES_PATH = Path(__file__).resolve().parents[1] / "queries" / "rag_queries.jsonl"


class _MetricSampler:
    """Poll a server's /metrics on a background thread while load runs."""

    def __init__(self, base_url: str, interval: float = 0.2) -> None:
        self.base_url = base_url
        self.interval = interval
        self.rows: list[dict] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.rows.append(summarize_snapshot(snapshot(self.base_url)))
            self._stop.wait(self.interval)

    def __enter__(self) -> _MetricSampler:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        # one final read so the aggregate reflects the end-of-run cumulative state
        self.rows.append(summarize_snapshot(snapshot(self.base_url)))


def _print_throughput_table(summaries: list[dict]) -> None:
    metrics = [
        ("n_ok", "successful requests"),
        ("throughput_rps", "throughput (req/s)"),
        ("aggregate_toks_per_sec", "aggregate tokens/s"),
        ("ttft_ms_p50", "TTFT p50 (ms)"),
        ("ttft_ms_p99", "TTFT p99 (ms)"),
        ("total_ms_p50", "end-to-end p50 (ms)"),
    ]
    engines = [s["engine"] for s in summaries]
    width = 22
    print("\n== throughput (mock servers, simulated compute) ==")
    print("metric".ljust(width) + "".join(e.rjust(14) for e in engines))
    for key, label in metrics:
        print(label.ljust(width) + "".join(str(s.get(key, "")).rjust(14) for s in summaries))


def _cache_summary(rows: list[dict]) -> dict:
    """Cold-start vs steady-state cumulative hit rate from the sampled rows.

    Cumulative hit rate rises monotonically as the shared preamble gets cached,
    so the first sample is the cold cache and the last is the hot steady state.
    """
    hits = [r["cache_hit_rate"] for r in rows] or [0.0]
    tree = [r.get("tree_cache_size_tokens", 0) for r in rows] or [0]
    return {
        "cold_hit_rate": round(hits[0], 4),
        "steady_hit_rate": round(hits[-1], 4),
        "tree_nodes": max(tree),
        "samples": len(rows),
    }


def _print_cache_table(cache_rows: dict[str, list]) -> None:
    fields = [
        ("cold_hit_rate", "hit rate (cold cache)"),
        ("steady_hit_rate", "hit rate (steady state)"),
        ("tree_nodes", "radix tree nodes"),
        ("samples", "samples"),
    ]
    engines = list(cache_rows.keys())
    summaries = {e: _cache_summary(cache_rows[e]) for e in engines}
    width = 24
    print("\n== prefix cache hit rate (radix vs block-hash, simulated) ==")
    print("metric".ljust(width) + "".join(e.rjust(14) for e in engines))
    for key, label in fields:
        print(label.ljust(width) + "".join(str(summaries[e].get(key, "")).rjust(14) for e in engines))


async def _bench_engine(name, client, queries, concurrency, warmup, duration, base_url):
    # explicit cold-cache baseline before any load touches the server
    baseline = summarize_snapshot(snapshot(base_url))
    with _MetricSampler(base_url) as sampler:
        results, wall = await _run_one_engine(
            name, client, queries,
            concurrency=concurrency, warmup_sec=warmup, duration_sec=duration,
            max_tokens=64, temperature=0.0,
        )
    return results, wall, [baseline] + sampler.rows


async def _run(concurrency: int, duration: int, warmup: int, out_dir: Path) -> int:
    sglang_srv, _, sglang_url = start_server(profile="sglang")
    vllm_srv, _, vllm_url = start_server(profile="vllm")
    print(f"mock sglang  -> {sglang_url}")
    print(f"mock vllm    -> {vllm_url}")

    queries = _load_queries(QUERIES_PATH)
    print(f"loaded {len(queries)} RAG queries with a shared preamble prefix")

    run_id = "offline-smoke"
    summaries: list[dict] = []
    cache_rows: dict[str, list] = {}
    try:
        for name, url in (("sglang", sglang_url), ("vllm", vllm_url)):
            client = (RagClient if name == "sglang" else VllmClient)(base_url=url, model="mock-qwen")
            results, wall, rows = await _bench_engine(
                name, client, queries, concurrency, warmup, duration, url
            )
            csv_path = out_dir / f"{run_id}-{name}.csv"
            _write_csv(csv_path, name, results)
            rows_dicts = [
                {
                    "engine": name, "id": r.id, "ok": int(r.ok),
                    "ttft_ms": r.ttft_ms, "total_ms": r.total_ms,
                    "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                    "error": r.error or "",
                }
                for r in results
            ]
            summaries.append(_summarize_engine(rows_dicts, wall))
            cache_rows[name] = rows

        _print_throughput_table(summaries)
        _print_cache_table(cache_rows)

        md_path, csv_path = build_report(summaries, out_dir, run_id)
        print(f"\nwrote throughput report: {md_path}")

        # structured JSON (xgrammar stand-in) against a fixture ticket
        print("\n== structured JSON (xgrammar-constrained decode, mock) ==")
        print(f"schema fields: {list(TRIAGE_JSON_SCHEMA['properties'].keys())}")
        ticket = (
            "Production checkout API is returning 503 for all EU customers since 14:20 UTC. "
            "Payments are failing. Escalating now."
        )
        out: Triage = await triage(sglang_url, "mock-qwen", ticket)
        Triage.model_validate(out.model_dump())  # re-validate the parsed object
        print("fixture ticket   : " + ticket[:70] + "...")
        print("validated Triage : " + json.dumps(out.model_dump()))
        print("schema validation: PASS")
    finally:
        sglang_srv.shutdown()
        vllm_srv.shutdown()

    print("\nOFFLINE SMOKE OK")
    return 0


def main() -> None:
    p = argparse.ArgumentParser(description="CPU-only offline smoke for the SGLang serving stack.")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--duration", type=int, default=2, help="measurement seconds per engine")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--out-dir", type=Path, default=None)
    args = p.parse_args()

    out_dir = args.out_dir or Path(tempfile.mkdtemp(prefix="sglang-smoke-"))
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    rc = asyncio.run(_run(args.concurrency, args.duration, args.warmup, out_dir))
    print(f"total wall: {time.perf_counter() - t0:.1f}s   artifacts: {out_dir}")
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
