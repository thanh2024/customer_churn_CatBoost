FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir \
    catboost==1.2.8 mlflow==3.5.1 sqlalchemy==2.0.44 numpy==2.4.6 pandas==2.3.3 \
    fastapi==0.168.3 pydantic==2.11.9 uvicorn==0.58.0 'psycopg[binary,pool]==3.3.10'
COPY src/ /app/src/
COPY infrastructure/postgres/migrations/006_prediction_logs.sql infrastructure/postgres/migrations/
ENV PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1 HOME=/tmp
USER 10001:10001
CMD ["uvicorn", "churn_mlops.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
