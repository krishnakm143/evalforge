FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

RUN useradd --create-home --uid 10001 evalforge
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install .
COPY data ./data
RUN mkdir -p /app/.evalforge_runs /app/.evalforge_cache && chown -R evalforge:evalforge /app

USER evalforge
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "evalforge.api:app", "--host", "0.0.0.0", "--port", "8000"]
