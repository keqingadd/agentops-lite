FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY agentops ./agentops
COPY app ./app

RUN useradd -m -u 10001 agentops && mkdir -p /app/data /app/traces && chown -R agentops:agentops /app/data /app/traces
USER agentops

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=2)"

CMD ["python", "-m", "uvicorn", "agentops.api:app", "--host", "0.0.0.0", "--port", "8000"]
