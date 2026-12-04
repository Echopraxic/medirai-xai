# MedirAI explainable lesion service. Build from the repository root:
#   docker build -f service/Dockerfile -t medirai-xai:1.0.0 .
# The model bundle is NOT in the image: mount it read-only at /models/bundle (see docker-compose.yml).
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    MEDIRAI_XAI_REPO=/app MEDIRAI_XAI_CONFIG=/config/config.yaml \
    NUMBA_CACHE_DIR=/tmp/numba MPLCONFIGDIR=/tmp/matplotlib HOME=/tmp

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# constraints.txt = the full environment the parity check passed with (transitive versions included)
COPY service/requirements.txt service/constraints.txt service/
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu126 \
    -r service/requirements.txt -c service/constraints.txt

# Only the research modules the pipeline imports (no data, outputs or splits)
COPY explain/*.py explain/
COPY explain/prompts explain/prompts
COPY trees/*.py trees/
COPY features/*.py features/
COPY segmentation/*.py segmentation/
COPY concepts/*.py concepts/
COPY interpret/*.py interpret/
COPY service/medirai_xai service/medirai_xai
COPY service/schema service/schema

RUN useradd --create-home --uid 10001 medirai && mkdir -p /data/medirai_xai && chown medirai /data/medirai_xai
USER medirai
WORKDIR /app/service
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s CMD python -c \
  "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/v1/health').status==200 else 1)"
CMD ["uvicorn", "medirai_xai.app:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
