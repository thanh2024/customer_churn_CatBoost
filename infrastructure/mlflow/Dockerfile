FROM python:3.11-slim
WORKDIR /opt/mlflow
RUN pip install --no-cache-dir mlflow==3.5.1 psycopg2-binary==2.9.11 boto3==1.40.62
# MLflow 3.5.1's tracking store imports a pool removed in SQLAlchemy 2.1.
RUN pip install --no-cache-dir sqlalchemy==2.0.44
COPY serve.py smoke.py ./
CMD ["python", "serve.py"]
