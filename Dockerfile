FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    AICORE_SECRETS_FILE=/nonexistent
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY rag_server ./rag_server
COPY data ./data
COPY scripts ./scripts
COPY eval ./eval
RUN useradd -m -u 10001 aicore && chown -R aicore /app
USER aicore
EXPOSE 8010
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8010"]
