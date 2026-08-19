.PHONY: help install dev-install fmt lint test smoke bench serve-sglang serve-vllm mock-server docker docker-compose clean

PYTHON ?= python3.12
PIP    ?= $(PYTHON) -m pip

help:
	@echo "targets:"
	@echo "  install         install runtime deps"
	@echo "  dev-install     install runtime + dev deps"
	@echo "  fmt             ruff format"
	@echo "  lint            ruff lint + mypy"
	@echo "  test            pytest with coverage"
	@echo "  smoke           run the offline CPU smoke (mock servers, no GPU)"
	@echo "  bench           run throughput bench against SGLANG_URL and VLLM_URL"
	@echo "  mock-server     run the mock SGLang server standalone on :30000"
	@echo "  serve-sglang    launch sglang server locally (needs a GPU)"
	@echo "  serve-vllm      launch vllm baseline server locally"
	@echo "  docker          build sglang image"
	@echo "  docker-compose  bring up sglang + vllm + prom + grafana + client"
	@echo "  clean           remove caches + pyc"

install:
	$(PIP) install -r requirements.txt

dev-install:
	$(PIP) install -e ".[dev]"

fmt:
	ruff format src tests

lint:
	ruff check src tests
	mypy src

test:
	pytest -q

smoke:
	$(PYTHON) -m src.bench.offline_smoke

mock-server:
	$(PYTHON) -m src.mock.sglang_server --port 30000 --profile sglang

bench:
	$(PYTHON) -m src.bench.run_bench --config configs/workload.yaml

serve-sglang:
	$(PYTHON) -m sglang.launch_server \
		--model-path Qwen/Qwen2.5-14B-Instruct \
		--port 30000 \
		--enable-radix-cache \
		--chunked-prefill-size 8192

serve-vllm:
	$(PYTHON) -m vllm.entrypoints.openai.api_server \
		--model Qwen/Qwen2.5-14B-Instruct \
		--port 30001 \
		--enable-prefix-caching \
		--gpu-memory-utilization 0.9

docker:
	docker build -t sglang-serve:local .

docker-compose:
	docker compose up -d

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage
