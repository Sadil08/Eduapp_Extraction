FROM python:3.12-slim
WORKDIR /app
# Fail closed: config.py treats anything except dev/local/test as production.
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ENVIRONMENT=production

COPY requirements-prod.txt .
RUN pip install --no-cache-dir -r requirements-prod.txt

COPY auth.py config.py main.py model_loader.py pdf_limits.py token_logger.py ./
RUN useradd --system app && mkdir logs && chown app logs
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/', timeout=4)" || exit 1
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
