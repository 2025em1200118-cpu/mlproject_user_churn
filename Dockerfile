# Optional container for the online inference service.
# Build:  docker build -t churn-api .
# Run:    docker run -p 8000:8000 churn-api
FROM python:3.13-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY serving/ serving/
COPY artifacts/ artifacts/

ENV PREDICTION_LOG=/app/logs/predictions.jsonl
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
