# Serves the prediction API. Train first so models/ exists:  python -m pdm.train
FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[serve]"

COPY models ./models
ENV PDM_MODEL=/app/models/lightgbm_FD001.joblib

RUN useradd --create-home appuser
USER appuser
EXPOSE 8000
CMD ["uvicorn", "pdm.api:app", "--host", "0.0.0.0", "--port", "8000"]
