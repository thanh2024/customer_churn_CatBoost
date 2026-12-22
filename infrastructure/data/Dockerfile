FROM python:3.11-slim AS dvc-tools
RUN python -m venv /opt/dvc && /opt/dvc/bin/pip install --no-cache-dir 'dvc[s3]==3.67.1'

FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-cache-dir '.[data]'
COPY --from=dvc-tools /opt/dvc /opt/dvc
RUN ln -s /opt/dvc/bin/dvc /usr/local/bin/dvc
COPY infrastructure/postgres/migrations/*.sql infrastructure/postgres/migrations/
COPY .dvc/config .dvc/config
ENTRYPOINT ["churn-data"]
