FROM python:3.12.5-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements-serving.lock ./requirements-serving.lock
RUN python -m pip install --upgrade pip && \
    python -m pip install -r requirements-serving.lock

RUN addgroup --system quantai && adduser --system --ingroup quantai quantai

COPY core ./core
COPY config ./config
RUN mkdir -p /app/artifacts/serving && chown -R quantai:quantai /app

USER quantai
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/live', timeout=3)"

CMD ["uvicorn", "core.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
