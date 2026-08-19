# sglang-serving-prefix-cache

Template deployment for SGLang serving a shared-preamble RAG workload, plus a client-side benchmark harness scaffold for comparing it against a vLLM baseline.

## What this repo is

RAG apps at scale often share a large preamble across users: a long
system prompt + a handful of few-shot examples get prepended to every
user query. That shared prefix is expensive to recompute on every
request. SGLang's RadixAttention keeps a prefix cache tree in GPU KV
memory and short-circuits the reprocessing cost when a new request
shares a common prefix with cached entries.

This repo is a reference deployment for that pattern (Docker, Kubernetes,
Helm) plus an async client + benchmark scaffold. It is NOT a validated
benchmark - no benchmark run on a real GPU is included here, and the
headline throughput comparison needs SGLang and vLLM running on real
hardware. Treat the serving stack as a starting point you would run
end-to-end on your own GPUs and metrics stack.

What you CAN run right now, with no GPU and no model download, is the
offline smoke: a mock SGLang server plus the real client, bench harness,
prefix-cache analysis, and structured-output machinery all wired together
on CPU. See "Quick start (runs offline)" below.

## Quick start (runs offline)

No GPU, no model download, no cluster. The smoke boots two in-process mock
servers (an SGLang-profile radix cache and a vLLM-profile block-hash cache),
drives the real async bench harness against them, samples the prefix-cache
metrics while load runs, renders the throughput report, and validates the
structured-JSON (xgrammar stand-in) path against a fixture ticket.

```
pip install httpx pydantic pyyaml
python -m src.bench.offline_smoke
```

Real output from a run on a laptop CPU:

```
mock sglang  -> http://127.0.0.1:58381
mock vllm    -> http://127.0.0.1:58382
loaded 20 RAG queries with a shared preamble prefix
[sglang] warmup 1s + measure 2s at C=8
[sglang] done: 512 measured requests over 2.0s
[vllm] warmup 1s + measure 2s at C=8
[vllm] done: 504 measured requests over 2.0s

== throughput (mock servers, simulated compute) ==
metric                        sglang          vllm
successful requests              512           504
throughput (req/s)             256.0         252.0
aggregate tokens/s            5006.5        4913.5
TTFT p50 (ms)                   26.0          26.4
TTFT p99 (ms)                   46.2          31.0
end-to-end p50 (ms)             31.5          32.3

== prefix cache hit rate (radix vs block-hash, simulated) ==
metric                          sglang          vllm
hit rate (cold cache)              0.0           0.0
hit rate (steady state)         0.9977        0.9857
radix tree nodes                  1428          1428
samples                              8             8

== structured JSON (xgrammar-constrained decode, mock) ==
schema fields: ['category', 'priority', 'needs_human', 'summary']
validated Triage : {"category": "billing", "priority": "p0", "needs_human": true, "summary": "..."}
schema validation: PASS

OFFLINE SMOKE OK
```

Honest read on those numbers: the throughput and TTFT come from a mock
whose compute is a simulated sleep, so they measure the Python/HTTP plumbing,
not a model. They are here to prove the harness runs end to end, not to
compare engines. The prefix-cache hit rate IS a real simulation of the
mechanism: a radix trie of the shared preamble climbs from a cold 0.0 to a
hot 0.9977 as identical prefixes get cached, and the vLLM-profile block-hash
cache tops out slightly lower (0.9857) because it only credits whole 16-token
blocks. The real throughput headline needs SGLang + vLLM on GPUs.

Run just the mock server on its own (for curl / your own client):

```
python -m src.mock.sglang_server --port 30000 --profile sglang
curl -s -X POST localhost:30000/generate -d '{"text":"shared preamble here"}'
curl -s localhost:30000/metrics | grep sglang:cache_hit_rate
```

Tests (25, all offline):

```
python -m pytest -q
# 25 passed
```

## Status and honest caveats

- No real-GPU benchmark numbers are quoted in this README. The offline
  smoke numbers above come from mock servers with simulated compute and
  are a plumbing check, not an engine comparison. A publishable headline
  needs SGLang + vLLM on real GPUs.
- `src/bench/prefix_cache_analysis.py` now reads the colon-form metric
  names SGLang actually exports (`sglang:cache_hit_rate`,
  `sglang:num_running_reqs`, etc.), which is what the mock server emits
  and what a real server emits. It still has no vLLM namespace support;
  point it at vLLM by editing `PROM_KEYS` and the summarize mapping.
- `monitoring/grafana-dashboard.json` still uses the older underscore-form
  series names and is a template only. The panels will show "No data"
  until you rewrite the queries against the colon-form names for the
  SGLang / vLLM versions you run. `tests/test_infra_yaml.py` only checks
  that it is valid JSON, not that the queries resolve.
- The docker compose "client" service sets endpoint env vars that
  `src/bench/run_bench.py` does not read. `run_bench.py` reads endpoints
  only from the workload YAML. Either edit `configs/workload.yaml` to
  point at `http://sglang:30000` / `http://vllm:8000`, or run the bench
  from the host.
- `tests/` is green: 25 tests pass offline. The streaming / mock-transport
  tests were failing because the mock response used a sync generator while
  the client runs on an httpx AsyncClient (which asserts an
  `AsyncByteStream`); the mock helpers now emit a real async byte stream
  and exercise the streaming path.
- The Helm / k8s / prometheus-adapter chain is validated only as far as
  the manifests parsing (`tests/test_infra_yaml.py`, plus `helm lint` in
  `ci/test.yml.example`). It is not brought up end to end here. The adapter
  rule in `docs/k8s_deploy.md` uses `sglang_num_running_reqs`, but SGLang
  exposes the metric as `sglang:num_running_reqs`. Fix the
  underscore-vs-colon spelling before wiring the HPA.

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

Grafana on `http://localhost:3000` (admin / admin). Prometheus on
`:9090`. The `sglang` and `vllm` services expose `/metrics`. The bundled
Grafana dashboard is a template with placeholder queries; see the
caveats section above.

## Kubernetes

`k8s/` has a manifest set: `deployment.yaml` requests one GPU,
`service.yaml` is a ClusterIP, `hpa.yaml` scales on a custom metric,
`pdb.yaml` keeps at least one replica up during voluntary disruptions,
`configmap.yaml` holds the launch flags and a PVC spec for the HF model
cache. See `docs/k8s_deploy.md` for the walk-through.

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

## How the prefix cache works (short version)

Every generated token in SGLang is stored as a node in a radix tree
keyed by token id sequences. When a new request arrives, SGLang walks
the tree from the root, matching as many tokens of the request's prompt
as possible against existing branches, and reuses the KV cache for the
matched prefix. Only the unmatched suffix gets prefilled.

For a shared-preamble RAG workload where every request starts with the
same long prefix, a hot cache means each new request only prefills its
short per-user suffix.

The vLLM baseline uses block-level hashing (16-token blocks by default),
which is simpler but fragments the cache more aggressively when
concurrent requests share only partial prefixes. Both approaches win vs
no cache; a comparison would need a controlled run on your own hardware.

`docs/architecture.md` has an ASCII diagram of a small radix tree and
walks through a two-request example; `docs/benchmark_methodology.md`
documents the intended harness knobs.

## Layout

```
src/
  client/                async clients for SGLang, vLLM, structured output demo
  bench/                 throughput + latency harness, report generator, prefix
                         cache analysis, offline_smoke orchestrator
  mock/                  CPU-only mock SGLang server (radix + block-hash profiles)
  preamble/              shared system prompt + few-shot examples
  queries/               sample RAG queries as jsonl
configs/                 workload spec (endpoints, concurrency)
monitoring/              prometheus scrape + grafana dashboard template
k8s/                     deployment, service, hpa, pdb, configmap
helm/sglang-serve/       parameterized chart
docs/                    architecture, benchmark methodology (template), k8s deploy
tests/                   partial unit tests (see caveats section)
```

## Deps

The actual runtime imports for the client / bench harness are small:

- `httpx`
- `pydantic`
- `pyyaml`

Dev only:

- `pytest`, `pytest-asyncio`, `ruff`, `mypy`

The server containers (SGLang, vLLM) bring their own Python stacks and
are not installed by this repo's `pip install`.

## License

MIT
