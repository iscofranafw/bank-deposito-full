FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY docs ./docs
COPY README.md .
RUN mkdir -p /app/data/raw /app/data/processed /app/data/rag/model-cache /app/artifacts /mlflow/artifacts

EXPOSE 8000
CMD ["uvicorn", "bank_deposito.main:app", "--host", "0.0.0.0", "--port", "8000"]
