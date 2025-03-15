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
benchmark - no benchmark run in this checkout produced credible numbers,
and the results tables that were previously committed have been removed.
Treat everything here as a starting point you would need to actually run
end-to-end on your own GPUs and metrics stack.

## Status and honest caveats

- No benchmark numbers are quoted in this README. The prior
  `benchmarks/results/results.md` and the pair of "baseline-feb2025"
  CSVs were removed after review because the numbers were internally
  inconsistent with the shipped closed-loop harness.
- `src/bench/prefix_cache_analysis.py` was written against a stale
  guess at SGLang's Prometheus metric names (underscore-separated) and
  does NOT match the colon-separated names SGLang actually exports
  (e.g. `sglang:cache_hit_rate`, `sglang:num_running_reqs`). It also
  has no vLLM support. If you want to use it, update `PROM_KEYS` and
  the parser to the metric names your server actually emits.
- `monitoring/grafana-dashboard.json` uses the same underscore-form
  series names and is a template only - the panels will show "No data"
  until you rewrite the queries against the real metric names for the
  SGLang / vLLM versions you run.
- The docker compose "client" service sets endpoint env vars that
  `src/bench/run_bench.py` does not currently read. `run_bench.py`
  reads endpoints only from the workload YAML. Either edit
  `configs/workload.yaml` to point at `http://sglang:30000` /
  `http://vllm:8000`, or run the bench from the host.
- `tests/` currently has failing tests in the streaming / mock
  transport paths on the pinned httpx version. Only the pure-arithmetic
  tests (message assembly, percentile math) reliably pass.
- The Helm / k8s / prometheus-adapter chain is unverified end-to-end
  in this checkout. The adapter rule in `docs/k8s_deploy.md` uses
  `sglang_num_running_reqs`, but SGLang exposes the metric as
  `sglang:num_running_reqs`. Fix the underscore-vs-colon spelling before
  wiring the HPA.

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
  bench/                 throughput + latency harness scaffold, report generator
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
