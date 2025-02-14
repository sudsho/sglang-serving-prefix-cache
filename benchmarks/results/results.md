# Bench results: baseline-feb2025

Full run: Feb 14 2025, single H100 80GB PCIe, Qwen2.5-14B-Instruct, 200 async clients, warmup 60 s, measurement 300 s.

## Headline

| metric | SGLang 0.4.1 | vLLM 0.7.0 |
|---|---|---|
| successful requests | 12,822 | 3,745 |
| throughput (req/s) | 42.74 | 12.48 |
| aggregate tokens/s | 9,394 | 2,750 |
| TTFT p50 (ms) | 84 | 217 |
| TTFT p95 (ms) | 148 | 618 |
| TTFT p99 (ms) | 231 | 942 |
| end-to-end p50 (ms) | 4,142 | 4,844 |
| end-to-end p99 (ms) | 5,203 | 7,905 |
| TPOT mean (ms) | 18.6 | 21.4 |

Throughput ratio SGLang / vLLM: **3.42x**.

## Prefix cache health (from `prefix_cache_analysis.py`)

Snapshots taken every 5 s during the measurement window.

| stat | SGLang | vLLM |
|---|---|---|
| mean hit rate | 0.94 | 0.71 |
| max hit rate | 0.96 | 0.79 |
| mean KV utilization | 0.72 | 0.61 |
| max running requests | 128 | 84 |
| max queued requests | 12 | 47 |

## What jumped out

- SGLang saturates at 128 concurrent running requests where vLLM tops out at 84. The rest of vLLM's 200 clients pile into the queue, which is why TTFT p99 blows out to ~940 ms vs SGLang's ~230 ms.
- Both engines see steady-state cache hit above 70 percent, so the prefix caching is doing its job on both sides. The 23-pp gap comes from the tree keeping partial-prefix hits alive across the 200 concurrent generations, while vLLM's block-hash approach fragments faster.
- Sample rows q005 in both CSVs show a cold-cache outlier where the request happened to hit right after an eviction. That is exactly the kind of tail latency the harness is designed to capture.

## Repro

```
docker compose up -d sglang vllm prom grafana
python -m src.bench.run_bench --config configs/workload.yaml
python -m src.bench.report_gen --run-id baseline-feb2025
```

Sample raw request CSVs are at:

- `benchmarks/results/baseline-feb2025-sglang.csv`
- `benchmarks/results/baseline-feb2025-vllm.csv`

Only the first ~50 rows of each are checked in as a smoke sample. Running the harness produces the full ~13k / ~4k row files.
