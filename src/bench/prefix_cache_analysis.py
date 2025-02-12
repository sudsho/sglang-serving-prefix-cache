"""Dump SGLang's radix tree / prefix cache stats.

SGLang exposes a few internal endpoints for scheduling telemetry. The one
we care about is `/get_server_info`, which returns the current cache
utilization + hit-rate metrics per model runner. We also poll the
Prometheus-formatted `/metrics` endpoint and pull out the counters that
matter for the "prefix cache tree health" story:

    sglang_num_used_tokens
    sglang_num_running_reqs
    sglang_num_queue_reqs
    sglang_cache_hit_rate         (0..1)
    sglang_tree_cache_size        (tokens)

Usage:
    python -m src.bench.prefix_cache_analysis --url http://localhost:30000
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field

import httpx


PROM_KEYS = [
    "sglang_num_used_tokens",
    "sglang_num_running_reqs",
    "sglang_num_queue_reqs",
    "sglang_cache_hit_rate",
    "sglang_tree_cache_size",
]


@dataclass
class CacheSnapshot:
    ts: float
    server_info: dict = field(default_factory=dict)
    prom: dict[str, float] = field(default_factory=dict)


def _parse_prometheus(text: str, keys: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    wanted = set(keys)
    for raw in text.splitlines():
        if raw.startswith("#") or not raw.strip():
            continue
        # metric{labels} value  timestamp?
        try:
            head, val = raw.rsplit(" ", 1)
        except ValueError:
            continue
        name = head.split("{", 1)[0].strip()
        if name in wanted:
            try:
                out[name] = float(val)
            except ValueError:
                pass
    return out


def snapshot(base_url: str, timeout: float = 5.0) -> CacheSnapshot:
    base_url = base_url.rstrip("/")
    info: dict = {}
    prom: dict[str, float] = {}
    with httpx.Client(timeout=timeout) as c:
        try:
            r = c.get(f"{base_url}/get_server_info")
            if r.status_code == 200:
                info = r.json()
        except httpx.HTTPError:
            pass
        try:
            r = c.get(f"{base_url}/metrics")
            if r.status_code == 200:
                prom = _parse_prometheus(r.text, PROM_KEYS)
        except httpx.HTTPError:
            pass
    return CacheSnapshot(ts=time.time(), server_info=info, prom=prom)


def summarize_snapshot(snap: CacheSnapshot) -> dict:
    hit_rate = snap.prom.get("sglang_cache_hit_rate", 0.0)
    used = snap.prom.get("sglang_num_used_tokens", 0.0)
    tree = snap.prom.get("sglang_tree_cache_size", 0.0)
    running = snap.prom.get("sglang_num_running_reqs", 0.0)
    queued = snap.prom.get("sglang_num_queue_reqs", 0.0)
    # server_info schema is version-dependent; grab a few defensive fields
    max_total = 0
    try:
        max_total = int(snap.server_info.get("max_total_num_tokens", 0))
    except (TypeError, ValueError):
        pass
    utilization = used / max_total if max_total else 0.0
    return {
        "ts": snap.ts,
        "cache_hit_rate": round(hit_rate, 4),
        "used_tokens": int(used),
        "tree_cache_size_tokens": int(tree),
        "running_reqs": int(running),
        "queued_reqs": int(queued),
        "kv_utilization": round(utilization, 4),
    }


def watch(base_url: str, interval: float, iters: int) -> list[dict]:
    out: list[dict] = []
    for _ in range(iters):
        snap = snapshot(base_url)
        summary = summarize_snapshot(snap)
        out.append(summary)
        print(json.dumps(summary))
        time.sleep(interval)
    return out


def aggregate(rows: list[dict]) -> dict:
    """Boil a list of snapshots down to a single row for the report."""
    if not rows:
        return {}
    hits = [r["cache_hit_rate"] for r in rows]
    util = [r["kv_utilization"] for r in rows]
    running = [r["running_reqs"] for r in rows]
    queued = [r["queued_reqs"] for r in rows]
    n = len(rows)
    return {
        "samples": n,
        "cache_hit_rate_mean": round(sum(hits) / n, 4),
        "cache_hit_rate_max": round(max(hits), 4),
        "kv_utilization_mean": round(sum(util) / n, 4),
        "kv_utilization_max": round(max(util), 4),
        "running_reqs_max": max(running),
        "queued_reqs_max": max(queued),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:30000")
    p.add_argument("--interval", type=float, default=5.0)
    p.add_argument("--iters", type=int, default=12, help="how many snapshots to take")
    p.add_argument("--out", type=str, default=None)
    args = p.parse_args()
    rows = watch(args.url, args.interval, args.iters)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
