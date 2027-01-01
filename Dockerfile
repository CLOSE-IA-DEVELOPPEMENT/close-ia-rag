FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-fra poppler-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
RUN useradd --system --uid 10001 --create-home appuser \
    && chown -R appuser:appuser /app
ENV HOST=0.0.0.0
ENV PORT=8000
# Un seul fil par lecture Tesseract : sous la limite de processeur du conteneur, plusieurs fils
# se gênent et l'analyse d'une photo passe de 1 à plus de 15 secondes.
ENV OMP_THREAD_LIMIT=1
EXPOSE 8000
USER appuser
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health', timeout=3)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
