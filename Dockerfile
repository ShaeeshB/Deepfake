# CPU image for the HTTP API and the CLI.  Model weights, the CLIP / embedding caches and (optionally) the local LLMs are mounted
# at run time, not baked in:
#   docker build -t deepfake .                               (add --build-arg WITH_LLM=1 to compile llama-cpp-python for the LLM agent / reports)
#   docker run --rm -p 8000:8000 -v "$PWD/models:/app/models" -v "$HOME/.cache:/root/.cache" deepfake
#   curl -F file=@clip.mp4 -F policy=scripted http://localhost:8000/v1/jobs
# The GPU build of the original environment (CUDA torch + llama.cpp with CUDA) is described in README §7.
FROM python:3.12-slim

ARG WITH_LLM=0
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
    && if [ "$WITH_LLM" = "1" ]; then apt-get install -y --no-install-recommends build-essential cmake; fi \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md LICENSE ./
COPY deepfake ./deepfake
COPY configs ./configs
COPY docs/kb ./docs/kb
RUN pip install ".[rag,api]" && if [ "$WITH_LLM" = "1" ]; then pip install ".[llm]"; fi
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/v1/health')"
ENTRYPOINT ["deepfake"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
