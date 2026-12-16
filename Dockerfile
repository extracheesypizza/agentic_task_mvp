FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng tesseract-ocr-rus \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 app \
    && useradd --uid 10001 --gid app --create-home app \
    && install -d -o app -g app /app/data

COPY backend/requirements*.txt ./backend/
RUN python -m pip install --no-cache-dir -r backend/requirements.txt

ARG RAG_MODE=lexical
RUN case "$RAG_MODE" in \
      lexical) ;; \
      chroma) python -m pip install --no-cache-dir -r backend/requirements-chroma.txt ;; \
      *) echo "Invalid RAG_MODE" >&2; exit 1 ;; \
    esac

COPY backend/ ./backend/
COPY frontend/ ./frontend/
COPY scripts/make_demo.py ./scripts/

USER app
EXPOSE 8000 8501
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
