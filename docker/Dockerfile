FROM python:3.11-slim@sha256:d53230baf257e695b3d3096b8bfe47bb24ebde171eb74b9d3c5164cf017849cf AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
WORKDIR /app

FROM base AS dependencies
COPY docker/requirements-service.txt .
RUN pip install --no-cache-dir --no-compile --target /deps -r requirements-service.txt \
    && find /deps -type d -name tests -prune -exec rm -rf {} +

FROM dependencies AS compact
RUN apt-get update && apt-get install -y --no-install-recommends binutils \
    && find /deps -name '*.so*' -type f -exec strip --strip-unneeded {} +

# No external data or artifact store is required at build time.
FROM compact AS trainer
ENV PYTHONPATH=/deps
COPY params.yaml .
COPY src/*.py src/
COPY src/data/*.py src/data/
COPY src/monitoring/segments.py src/monitoring/
RUN python -m src.data.generate && python -m src.data.prepare \
    && python -m src.train --no-mlflow && python -m src.evaluate

FROM ghcr.io/mlflow/mlflow:v2.22.2@sha256:d245f6fd0413d7b2dab6237373283cf4413df9aaacf3aaa711c261ae372bd027 AS tracking
RUN python -m pip install --no-cache-dir boto3==1.38.46 psycopg2-binary==2.9.10
WORKDIR /lab
COPY docker/registry.py .
COPY --from=trainer /app/models/model.joblib .
COPY --from=trainer /app/reports/eval_metrics.json .
ENTRYPOINT ["python", "registry.py"]

# Собираем минимальную файловую систему без установщика, заголовков и кэша байткода.
FROM base AS runtime-base
RUN useradd --create-home --uid 10001 appuser \
    && python -m pip uninstall -y setuptools wheel pip \
    && rm -rf /usr/local/include /usr/local/lib/python3.11/ensurepip \
    && find /usr/local/lib -type d -name __pycache__ -prune -exec rm -rf {} +

FROM scratch AS runtime
COPY --from=runtime-base / /
ENV PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
WORKDIR /app
COPY --from=compact /deps /usr/local/lib/python3.11/site-packages/
COPY --from=trainer /app/models/ models/
COPY params.yaml .
COPY examples/request.json examples/
COPY src/ src/
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=4s --start-period=15s --retries=5 \
  CMD python -c "import json,urllib.request; assert json.load(urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=3))['model_loaded']"
CMD ["python", "-m", "uvicorn", "src.service.app:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
