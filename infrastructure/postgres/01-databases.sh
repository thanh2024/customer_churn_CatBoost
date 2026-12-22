#!/bin/sh
set -eu
psql -X --set=ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname postgres <<'SQL'
\getenv churn_password CHURN_DB_PASSWORD
\getenv mlflow_password MLFLOW_DB_PASSWORD
CREATE ROLE churn_app LOGIN PASSWORD :'churn_password';
CREATE ROLE mlflow_app LOGIN PASSWORD :'mlflow_password';
CREATE DATABASE churn_ops OWNER churn_app;
CREATE DATABASE mlflow OWNER mlflow_app;
REVOKE CONNECT ON DATABASE churn_ops FROM PUBLIC;
REVOKE CONNECT ON DATABASE mlflow FROM PUBLIC;
SQL
