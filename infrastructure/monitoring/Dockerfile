FROM python:3.11-slim AS dvc-tools
RUN python -m venv /opt/dvc && /opt/dvc/bin/pip install --no-cache-dir 'dvc[s3]==3.67.1'

FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir \
    evidently==0.7.21 pandas==2.3.3 pandera==0.37.1 boto3==1.40.62 \
    psycopg[binary]==3.3.10 PyYAML==6.0.3
RUN pip install --no-cache-dir APScheduler==3.11.4
RUN pip install --no-cache-dir catboost==1.2.8 mlflow==3.5.1
COPY --from=dvc-tools /opt/dvc /opt/dvc
RUN ln -s /opt/dvc/bin/dvc /usr/local/bin/dvc
COPY src/ /app/src/
COPY .dvc/config .dvc/config
COPY infrastructure/postgres/migrations/007_monitoring_runs.sql infrastructure/postgres/migrations/
RUN useradd --system --uid 10001 --user-group --create-home --home-dir /home/monitor monitor
ENV PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1 HOME=/home/monitor
USER 10001:10001
ENTRYPOINT ["python", "-m", "churn_mlops.monitoring.monthly"]
