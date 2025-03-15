# Kubernetes deploy

## Prereqs

- A cluster with GPU nodes and the NVIDIA device plugin installed.
- A default storage class that supports RWO volumes (for the HF model
  cache PVC in `k8s/configmap.yaml`).
- Prometheus + `prometheus-adapter` if you want the HPA to scale on the
  custom `sglang_num_running_reqs` metric.

## Raw manifests

Order matters here because the deployment references the configmap and
the PVC.

```bash
kubectl create namespace llm-serving

kubectl apply -f k8s/configmap.yaml
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl apply -f k8s/pdb.yaml
kubectl apply -f k8s/hpa.yaml
```

Watch the pod come up. The first startup pulls the model weights, which
can take several minutes; the startup probe is configured with a long
grace so the pod does not restart during load.

```bash
kubectl -n llm-serving get pods -w
kubectl -n llm-serving logs -f deploy/sglang-serve
```

Once ready:

```bash
kubectl -n llm-serving port-forward svc/sglang-serve 30000:80
curl http://localhost:30000/v1/models
```

## Helm

```bash
helm upgrade --install sglang ./helm/sglang-serve \
  --namespace llm-serving --create-namespace \
  --set serve.modelId=Qwen/Qwen2.5-14B-Instruct \
  --set hfCache.storageClass=gp3 \
  --set hpa.maxReplicas=8
```

To pin a specific image tag:

```bash
helm upgrade --install sglang ./helm/sglang-serve \
  --set image.tag=v0.4.1.post1-cu121
```

## Prometheus + custom metrics for HPA

The HPA manifest and the adapter rule sketched below are TEMPLATES.
SGLang exposes its metrics with colon-separated names
(e.g. `sglang:num_running_reqs`), not underscore-separated names.
Before wiring the HPA end-to-end, confirm the exact metric name your
SGLang build exports via `curl http://<pod>:30000/metrics` and use that
spelling consistently in the pod annotation, prometheus scrape config,
prometheus-adapter rule, and the HPA `metric.name` field. The values
below use underscores as a placeholder and will not resolve as-is.

1. **Scrape SGLang.** The deployment pod has `prometheus.io/scrape:
   true` annotations, so if you run prometheus-operator with the
   default kubelet ServiceMonitor set, it will pick it up. If you run
   plain Prometheus, use a scrape config like `monitoring/prometheus.yml`
   pointed at the pod IPs.

2. **Expose the metric via prometheus-adapter.** A rule of the shape:

   ```yaml
   rules:
     - seriesQuery: '<your-metric-name>{namespace!="",pod!=""}'
       resources:
         overrides:
           namespace: {resource: "namespace"}
           pod: {resource: "pod"}
       name:
         matches: "<your-metric-name>"
         as: "<your-metric-name>"
       metricsQuery: 'avg_over_time(<<.Series>>{<<.LabelMatchers>>}[1m])'
   ```

3. **Confirm the HPA sees it.** `kubectl -n llm-serving get hpa
   sglang-serve` should show a numeric value, not `<unknown>`.

## Grafana

The dashboard JSON at `monitoring/grafana-dashboard.json` is a
template with placeholder PromQL queries against a made-up metric-name
scheme. It will render "No data" against a real SGLang or vLLM until
you rewrite the panel queries to match the metric names your servers
actually expose (SGLang uses colons, vLLM uses `vllm:...` and different
names again, e.g. `vllm:gpu_prefix_cache_hit_rate`).

Intended panels once queries are fixed:

- Prefix cache hit rate (SGLang + vLLM)
- Throughput (req/s)
- TTFT histogram quantiles (p50, p99)
- Running vs queued requests
- KV cache utilization
- Tokens generated per second

## Rolling upgrades

The deployment uses `maxUnavailable: 0, maxSurge: 1`. A rolling upgrade
brings up the new pod, waits for its startup probe to pass (which
includes model download), then terminates the old pod. Combined with
the PDB `minAvailable: 1`, node drains will never take the last replica
offline.

Model swaps happen by updating `MODEL_ID` in the configmap and
`kubectl rollout restart deploy/sglang-serve`. The startup probe will
absorb the fresh weight download.
