# SGLang serving image. Based on the upstream lmsysorg image for Feb 2025.
#
# The upstream already ships CUDA 12.1, torch 2.5, flashinfer, and sglang
# 0.4.1. We layer the bench + client code on top so a single image can
# both serve and act as the load generator.

FROM lmsysorg/sglang:v0.4.1.post1-cu121

WORKDIR /app

# copy dep specs first for layer caching
COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY configs ./configs
COPY monitoring ./monitoring

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

EXPOSE 30000
EXPOSE 8000

# entrypoint runs sglang by default; docker-compose overrides for the
# client container
CMD ["python3", "-m", "sglang.launch_server", \
     "--model-path", "Qwen/Qwen2.5-14B-Instruct", \
     "--port", "30000", \
     "--enable-radix-cache", \
     "--chunked-prefill-size", "8192", \
     "--enable-metrics"]
