# Benchmark methodology

The results in `benchmarks/results/results.md` were produced with the
harness in `src/bench/run_bench.py`. This document lists the exact
knobs, the caveats, and the things that would change the numbers.

## Hardware and software

- 1 x NVIDIA H100 80GB PCIe (one card, no NVLink pair)
- Intel Xeon Platinum, 32 vCPU allocated to each server container
- Ubuntu 22.04, CUDA 12.1, driver 550.x
- SGLang 0.4.1.post1 on the `lmsysorg/sglang:v0.4.1.post1-cu121` image
- vLLM 0.7.0 on `vllm/vllm-openai:v0.7.0`
- torch 2.5.1, flashinfer 0.2, transformers 4.48.0
- Client and both servers on the same host to keep the network out of it

## Model

`Qwen/Qwen2.5-14B-Instruct` at BF16. No quantization. Both engines
default their KV cache dtype to auto (BF16 for this model).

## Workload

- 200 async clients (`configs/workload.yaml`, `concurrency: 200`)
- 60 s warmup + 300 s measurement window
- Every request shares the same system prompt (~1180 tokens) and the
  same 8 few-shot turns (~2640 tokens), for a shared prefix of ~3820
  tokens
- User query varies per request but is drawn from the same 20-query
  bank in `src/queries/rag_queries.jsonl`
- `max_tokens=256`, `temperature=0.0`

## What is measured

Per request the harness records:

- `ttft_ms`: milliseconds from request send to the first streamed
  content token
- `total_ms`: milliseconds from send to `[DONE]`
- `prompt_tokens`, `completion_tokens`: from the server's `usage`
  block (both engines send it as the last streamed chunk)

At summary time:

- **throughput_rps** = successful requests / measurement wall
- **aggregate tokens per sec** = sum(completion_tokens) / wall
- **TTFT p50/p95/p99** = percentiles over per-request ttft_ms
- **TPOT mean** = mean of `(total - ttft) / (completion_tokens - 1)`
  across ok requests with `completion_tokens > 1`

Prefix cache stats come from `prefix_cache_analysis.py`, which polls
`/get_server_info` and `/metrics` at 5 s intervals during the measurement
window and averages.

## Caveats and things that change the numbers

- **Warmup matters.** Both engines are cold at t=0. The first 30 to 60 s
  is dominated by model load + first-hit prefill for the shared preamble.
  We discard warmup measurements.
- **Concurrency saturation is not the same for both engines.** SGLang
  saturated around 128 running requests here; vLLM around 84. That is
  scheduler behavior, not a fixed model limit, and it moves with
  `mem-fraction-static` on the SGLang side and `gpu-memory-utilization`
  on the vLLM side.
- **Cache is warm by design.** This benchmark deliberately picks a
  workload where prefix caching is worth the most. On a workload with
  totally distinct prompts per request (say, personalized long-context
  code review), the SGLang vs vLLM gap would shrink.
- **Streaming affects TTFT numbers.** Both engines were run with SSE
  streaming. If you switch to non-streaming the reported TTFT becomes
  the same as the total, which is not the metric you want.
- **The measurement server is the same physical box.** Cross-host
  numbers would add p99 latency in the tens of ms.
- **The vLLM 0.7 chunked prefill config is the default.** Tuning
  `max_num_partial_prefills` and `long_prefill_token_threshold` could
  narrow the gap; we ran the default so the comparison is against
  vLLM out of the box.

## Re-running the exact bench

```bash
# 1. start both servers (skip if you already have them)
docker compose up -d sglang vllm prom grafana

# 2. wait until both are ready
curl -f http://localhost:30000/health
curl -f http://localhost:30001/health

# 3. drive load and capture cache stats in parallel
python -m src.bench.run_bench --config configs/workload.yaml &
python -m src.bench.prefix_cache_analysis \
  --url http://localhost:30000 --interval 5 --iters 60 \
  --out benchmarks/results/cache-sglang.jsonl
wait

# 4. produce the report
python -m src.bench.report_gen --run-id baseline-feb2025
```

Full run takes ~7 minutes wall (60 s warmup + 300 s measurement + a small
tail for the async workers to drain).
