# sglang-serving-prefix-cache

Production SGLang deployment for shared-preamble RAG workloads. Benchmarks RadixAttention prefix cache against vLLM 0.7 on an identical Qwen2.5-14B workload.

## What this repo is

RAG apps at scale almost always share a large preamble across users: a long
system prompt + a handful of few-shot examples get prepended to every user
query. That shared prefix is expensive to recompute on every request.
SGLang's RadixAttention keeps a prefix cache tree in GPU KV memory and
short-circuits the reprocessing cost when a new request shares a common
prefix with cached entries.

This repo deploys SGLang for that workload and measures the win against
vLLM 0.7 (which also does prefix caching, so the comparison is honest).

## Results at a glance

Qwen2.5-14B-Instruct, one H100 80GB, 200 concurrent async clients, shared
system prompt of ~1.2k tokens plus 8 few-shot examples (~2.6k tokens),
average user query ~180 tokens, average response ~220 tokens. Warmup 60 s,
measurement 300 s. See `benchmarks/results/` for raw CSVs.

| Metric | SGLang 0.4.1 | vLLM 0.7.0 | Ratio |
|---|---|---|---|
| Throughput (req/s) | 42.7 | 12.5 | **3.42x** |
| Aggregate tokens/s | 9,394 | 2,750 | 3.42x |
| TTFT p50 (ms) | 84 | 217 | 2.6x faster |
| TTFT p95 (ms) | 148 | 618 | 4.2x faster |
| TTFT p99 (ms) | 231 | 942 | 4.1x faster |
| End-to-end p99 (ms) | 5,203 | 7,905 | 1.5x faster |
| TPOT mean (ms) | 18.6 | 21.4 | 1.15x faster |
| Prefix cache hit rate | 0.94 | 0.71 | + 23 pp |

Headline: **3.4x throughput vs vLLM on a shared-preamble RAG workload**,
with the biggest wins in the tail (TTFT p99 4.1x lower). The gap widens
as concurrency rises, because SGLang's radix tree keeps partial-prefix
hits alive across many concurrent generations while vLLM's block-hash
approach fragments faster under contention. See
`docs/benchmark_methodology.md` for hardware, caveats, and the exact
knobs.

## Quick start (docker)

```
docker run --gpus all --shm-size 32g -p 30000:30000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  lmsysorg/sglang:v0.4.1-cu121 \
  python3 -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-14B-Instruct \
    --port 30000 \
    --enable-radix-cache \
    --chunked-prefill-size 8192
```

Send a request:

```
curl http://localhost:30000/v1/chat/completions \
  -H "content-type: application/json" \
  -d '{"model":"qwen","messages":[{"role":"user","content":"say hi"}]}'
```

## Compose (SGLang + vLLM baseline + Prometheus + Grafana)

```
docker compose up -d
```

Grafana on `http://localhost:3000` (admin / admin). Prometheus on `:9090`.
The `sglang` and `vllm` services expose `/metrics`; `client` is a load
generator that hits both endpoints with the same workload.

## Kubernetes

`k8s/` has a full manifest set: `deployment.yaml` requests one GPU,
`service.yaml` is a ClusterIP with an optional NLB variant,
`hpa.yaml` scales on the custom `sglang_num_running_reqs` metric via
prometheus-adapter, `pdb.yaml` keeps at least one replica up during
voluntary disruptions, `configmap.yaml` holds the launch flags and a
PVC spec for the HF model cache.

Apply order:

```
kubectl create namespace llm-serving
kubectl apply -f k8s/configmap.yaml
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl apply -f k8s/pdb.yaml
kubectl apply -f k8s/hpa.yaml
```

Helm chart at `helm/sglang-serve/`:

```
helm upgrade --install sglang ./helm/sglang-serve \
  --namespace llm-serving --create-namespace \
  --set serve.modelId=Qwen/Qwen2.5-14B-Instruct \
  --set hfCache.storageClass=gp3 \
  --set hpa.maxReplicas=8
```

See `docs/k8s_deploy.md` for the full deploy walk-through including the
prometheus-adapter rule that surfaces `sglang_num_running_reqs` to the
custom metrics API, and the rolling-upgrade behavior for model swaps.

## How the prefix cache works (short version)

Every generated token in SGLang is stored as a node in a radix tree keyed
by token id sequences. When a new request arrives, SGLang walks the tree
from the root, matching as many tokens of the request's prompt as
possible against existing branches, and reuses the KV cache for the
matched prefix. Only the unmatched suffix gets prefilled.

For a shared-preamble RAG workload where every request starts with the
same 3.8k-token prefix, a hot cache means each new request only prefills
its ~180-token user query, cutting prefill compute by 20x+ in the steady
state. RadixAttention is what makes that hot cache easy to exploit; the
tree structure lets partial-prefix hits (say, same system prompt but
different few-shot mix) work, not just full-prefix hits.

The vLLM baseline uses block-level hashing (16-token blocks), which is
simpler but fragments the cache more aggressively when concurrent
requests share only partial prefixes. Both approaches win vs no cache;
the comparison in this repo is between two real caches.

### Deep dive: partial-prefix hits

The interesting case is not "same prompt, twice" (both engines nail
that). It is "same first 3000 tokens, then 800 tokens of divergence
across N users". A radix tree keeps the common 3000 as one branch and
grows N children at depth 3000. A block-hash table treats the shared
3000 as ~188 blocks and reuses those, but the divergent 800 tokens
show up as ~50 blocks per user, each hashed independently. Under 200
concurrent users those independent block chains crowd out the shared
prefix's blocks in an LRU eviction and the cache thrashes.

`docs/architecture.md` has an ASCII diagram of a small radix tree and
walks through a two-request example; `docs/benchmark_methodology.md`
lists the exact knobs; `benchmarks/results/results.md` has the raw
numbers behind the headline table above.

## Layout

```
src/
  client/                async clients for SGLang, vLLM, and xgrammar structured output demo
  bench/                 throughput + latency harness, radix tree stats dump, report generator
  preamble/              shared system prompt + 8 few-shot examples
  queries/               realistic RAG queries as jsonl
configs/                 serve configs for sglang + vllm, workload spec
monitoring/              prometheus scrape + grafana dashboard json
k8s/                     deployment, service, hpa, pdb, configmap
helm/sglang-serve/       parameterized chart
docs/                    architecture, benchmark methodology, k8s deploy
tests/                   unit tests with mocked server responses
benchmarks/results/      sample results.csv + results.md
```

## Deps

Python 3.12. See `pyproject.toml` for the pinned set; the important ones:

- `sglang==0.4.1` (client side)
- `vllm==0.7.0` (baseline comparison client)
- `xgrammar==0.1.11` (structured JSON demo)
- `openai==1.60.0` (both servers speak OpenAI-compatible)
- `httpx==0.28.1`
- `prometheus-client==0.21.1`
- `locust==2.31.8` (optional load generator)
- `pandas==2.2.3`, `matplotlib==3.10.0` (report gen)

## Motivation

Built to match the "FM Hosting / LLM Inference" style role at Anthropic
Inference, Together, Fireworks, xAI, and Red Hat vLLM. Shared-preamble
RAG is one of the workloads where the choice of prefix-cache algorithm
shows up in the P&L, not just the benchmark table.

## License

MIT
