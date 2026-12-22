FROM phase4
RUN pip install --no-cache-dir \
    catboost==1.2.8 scikit-learn==1.7.2 mlflow==3.5.1 sqlalchemy==2.0.44 \
    zenml==0.91.2 s3fs==2026.9.0 'aiobotocore[boto3]==3.10.0' aws-profile-manager
RUN pip install --no-cache-dir fastapi==0.168.3 httpx==0.28.1 'psycopg[binary,pool]==3.3.10'
COPY src/ /app/src/
COPY infrastructure/postgres/migrations/006_prediction_logs.sql infrastructure/postgres/migrations/008_retraining_runs.sql infrastructure/postgres/migrations/
ENV PYTHONPATH=/app/src
ENTRYPOINT ["python", "-m", "churn_mlops.pipelines.training"]
