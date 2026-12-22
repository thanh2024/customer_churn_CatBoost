FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-cache-dir '.[drive]'
COPY infrastructure/postgres/migrations/003_drive_collection.sql infrastructure/postgres/migrations/
ENTRYPOINT ["churn-drive"]
