# Multi-stage minimal runtime container for RibMap-X v1.0.0.
# Excludes training scripts, CT volumes, DRR simulation, evaluation suites, and datasets.

FROM python:3.12-slim AS builder

WORKDIR /build
COPY src ./src
COPY configs ./configs
COPY scripts ./scripts
COPY requirements_runtime.txt runtime_versions.json LICENSE ./
COPY docs/DEPLOYMENT_GUIDE.md docs/DEMO_RUNBOOK.md docs/RELEASE_NOTES.md ./docs/

RUN python scripts/build_release_bundle.py \
    --output /bundle \
    --skip-docs-missing

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1 \
    RIBMAPX_HOME=/app \
    HF_HOME=/data/hf_cache

RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /bundle/requirements_runtime.txt /bundle/runtime_versions.json ./

RUN python -m pip install --upgrade pip \
    && python -c "import json; t,v=json.load(open('runtime_versions.json'))['cpu']; print(f'torch=={t}+cpu\\ntorchvision=={v}+cpu')" > /tmp/cpu.txt \
    && python -m pip install -r /tmp/cpu.txt --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install -r requirements_runtime.txt

RUN --mount=type=bind,from=builder,source=/bundle,target=/release,rw \
    python -m pip install --no-deps /release
COPY --from=builder /bundle /app

RUN ribmapx-setup --check-env --expected-backend cpu \
    && useradd --create-home --uid 10001 ribmapx \
    && mkdir -p /data/hf_cache \
    && chown -R ribmapx:ribmapx /data

USER ribmapx
EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/api/health', timeout=3)"

CMD ["ribmapx-viewer", "--host", "0.0.0.0", "--port", "8765", "--device", "cpu"]
