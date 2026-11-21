# One container: FastAPI app + static web page + trained models. No Ollama, no database.
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src:/app \
    MPLBACKEND=Agg

# xgboost needs OpenMP at runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-app.txt .
RUN pip install -r requirements-app.txt

COPY src/ src/
COPY app/ app/
COPY models/ models/
COPY data_snapshots/experiment_2_snapshot.csv data_snapshots/

# Non-root user; /retrain writes to models/, data_snapshots/ and results/backups/
RUN useradd --create-home appuser \
    && mkdir -p results/backups \
    && chown -R appuser:appuser models data_snapshots results
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
