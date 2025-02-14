"""Throughput + latency bench harness.

Reads a workload spec, spawns N async workers per endpoint, runs for a
warmup + measurement window, and dumps a per-request CSV plus a summary
JSON to the results directory.

Usage:
    python -m src.bench.run_bench --config configs/workload.yaml
    python -m src.bench.run_bench --config configs/workload.yaml --engines sglang
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
import yaml

from src.client.rag_client import RagClient, RagRequest, RagResult
from src.client.vllm_client import VllmClient


def _load_queries(path: Path) -> list[RagRequest]:
    reqs: list[RagRequest] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            reqs.append(RagRequest(id=obj["id"], question=obj["question"], docs=obj["docs"]))
    if not reqs:
        raise ValueError(f"no queries loaded from {path}")
    return reqs


async def _worker(
    worker_id: int,
    client: RagClient,
    queries: list[RagRequest],
    http: httpx.AsyncClient,
    stop_at: float,
    max_tokens: int,
    temperature: float,
    results: list[RagResult],
    start_recording_at: float,
) -> None:
    rng = random.Random(worker_id)
    while True:
        now = time.perf_counter()
        if now >= stop_at:
            return
        q = rng.choice(queries)
        res = await client.ask(http, q, max_tokens=max_tokens, temperature=temperature)
        if time.perf_counter() >= start_recording_at:
            results.append(res)


async def _run_one_engine(
    name: str,
    client: RagClient,
    queries: list[RagRequest],
    concurrency: int,
    warmup_sec: int,
    duration_sec: int,
    max_tokens: int,
    temperature: float,
) -> tuple[list[RagResult], float]:
    """Fan out `concurrency` workers, run for warmup + duration.

    Returns the list of measured results (post-warmup) and the actual wall
    time of the measurement window (may drift by a few hundred ms because
    workers finish their in-flight request before shutting down).
    """
    limits = httpx.Limits(max_connections=concurrency * 2, max_keepalive_connections=concurrency)
    results: list[RagResult] = []
    async with httpx.AsyncClient(limits=limits) as http:
        t0 = time.perf_counter()
        start_recording_at = t0 + warmup_sec
        stop_at = t0 + warmup_sec + duration_sec
        tasks = [
            asyncio.create_task(
                _worker(
                    i,
                    client,
                    queries,
                    http,
                    stop_at,
                    max_tokens,
                    temperature,
                    results,
                    start_recording_at,
                )
            )
            for i in range(concurrency)
        ]
        print(
            f"[{name}] warmup {warmup_sec}s + measure {duration_sec}s at C={concurrency}",
            flush=True,
        )
        measured_start = time.perf_counter()
        await asyncio.gather(*tasks)
        measured_end = time.perf_counter()
    # measurement window is stop_at - start_recording_at, but if workers
    # were still draining at stop_at we prefer the actual last-observed
    # wall clock rather than the nominal window.
    wall = max(1e-3, min(duration_sec, measured_end - max(measured_start, start_recording_at)))
    print(f"[{name}] done: {len(results)} measured requests over {wall:.1f}s", flush=True)
    return results, wall


def _write_csv(path: Path, engine: str, results: list[RagResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "engine",
                "id",
                "ok",
                "ttft_ms",
                "total_ms",
                "prompt_tokens",
                "completion_tokens",
                "error",
            ]
        )
        for r in results:
            w.writerow(
                [
                    engine,
                    r.id,
                    int(r.ok),
                    round(r.ttft_ms, 2),
                    round(r.total_ms, 2),
                    r.prompt_tokens,
                    r.completion_tokens,
                    r.error or "",
                ]
            )


def _summarize(engine: str, results: list[RagResult], wall_sec: float) -> dict[str, Any]:
    from .report_gen import percentile

    ok = [r for r in results if r.ok]
    ttfts = sorted(r.ttft_ms for r in ok)
    totals = sorted(r.total_ms for r in ok)
    completion_toks = sum(r.completion_tokens for r in ok)
    tpots = [
        (r.total_ms - r.ttft_ms) / max(1, r.completion_tokens - 1)
        for r in ok
        if r.completion_tokens > 1
    ]
    return {
        "engine": engine,
        "measured_requests": len(results),
        "successful": len(ok),
        "throughput_rps": round(len(ok) / max(1e-9, wall_sec), 3),
        "aggregate_tokens_per_sec": round(completion_toks / max(1e-9, wall_sec), 1),
        "ttft_ms_p50": round(percentile(ttfts, 0.50), 1),
        "ttft_ms_p95": round(percentile(ttfts, 0.95), 1),
        "ttft_ms_p99": round(percentile(ttfts, 0.99), 1),
        "total_ms_p50": round(percentile(totals, 0.50), 1),
        "total_ms_p99": round(percentile(totals, 0.99), 1),
        "tpot_ms_mean": round(sum(tpots) / max(1, len(tpots)), 2) if tpots else 0.0,
    }


def _client_for(engine: str, base_url: str, model: str) -> RagClient:
    if engine == "sglang":
        return RagClient(base_url=base_url, model=model)
    if engine == "vllm":
        return VllmClient(base_url=base_url, model=model)
    raise ValueError(f"unknown engine: {engine}")


async def _main_async(cfg_path: Path, engines: list[str]) -> None:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    queries = _load_queries(Path(cfg["queries_path"]))
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = cfg.get("run_id", time.strftime("%Y%m%d-%H%M%S"))

    summaries: list[dict[str, Any]] = []
    for engine in engines:
        base = cfg["endpoints"][engine]
        client = _client_for(engine, base, cfg["model"])
        res, wall = await _run_one_engine(
            engine,
            client,
            queries,
            concurrency=cfg["concurrency"],
            warmup_sec=cfg["warmup_sec"],
            duration_sec=cfg["duration_sec"],
            max_tokens=cfg["max_tokens"],
            temperature=cfg["temperature"],
        )
        csv_path = out_dir / f"{run_id}-{engine}.csv"
        _write_csv(csv_path, engine, res)
        summary = _summarize(engine, res, wall)
        summaries.append(summary)
        print(json.dumps(summary, indent=2))

    (out_dir / f"{run_id}-summary.json").write_text(
        json.dumps(summaries, indent=2), encoding="utf-8"
    )

    # produce the human-facing report right after the run so we do not have
    # to remember to invoke report_gen separately.
    from .report_gen import build_report

    md_path, csv_path = build_report(summaries, out_dir, run_id)
    print(f"[report] {md_path}")
    print(f"[report] {csv_path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, type=Path)
    p.add_argument(
        "--engines",
        default="sglang,vllm",
        help="comma-separated list of engines to bench",
    )
    args = p.parse_args()
    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    asyncio.run(_main_async(args.config, engines))


if __name__ == "__main__":
    main()
