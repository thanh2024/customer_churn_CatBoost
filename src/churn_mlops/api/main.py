"""FastAPI serving for the pinned CatBoost V1 registry version."""

from contextlib import asynccontextmanager
import logging
import os
from uuid import uuid4

from fastapi import APIRouter, FastAPI, HTTPException, Request
import mlflow
import psycopg

from churn_mlops.api.schemas import LOG_FIELDS, ModelInfo, ModelVersion, PredictionRequest, PredictionResponse
from churn_mlops.model.predict import load_serving_model
from churn_mlops.storage.predictions import migrate_prediction_logs, prediction_pool, record_prediction

LOGGER = logging.getLogger(__name__)
router = APIRouter()


def resolve_serving_version(tracking, name, version, alias):
    if not alias:
        return version
    registry = mlflow.MlflowClient(tracking_uri=tracking, registry_uri=tracking)
    return registry.get_registered_model(name).aliases.get(alias, version)


def _production_model():
    tracking = os.environ["MLFLOW_TRACKING_URI"]
    name = os.environ.get("CHURN_MODEL_NAME", "telco-churn-catboost")
    version = os.environ.get("CHURN_MODEL_VERSION", "1")
    alias = os.environ.get("CHURN_MODEL_ALIAS")
    return load_serving_model(tracking, name, resolve_serving_version(tracking, name, version, alias))


def create_app(model_loader=_production_model, pool_factory=prediction_pool):
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        model = model_loader()
        if set(model.features) != set(PredictionRequest.model_fields) - LOG_FIELDS:
            raise RuntimeError("Model schema is incompatible with the V1 prediction request")
        with pool_factory() as pool:
            pool.wait(timeout=10)
            migrate_prediction_logs(pool)
            app.state.model = model
            app.state.pool = pool
            LOGGER.info("Loaded model %s", model.uri)
            yield

    app = FastAPI(title="Telco Churn Prediction", version="1.0.0", lifespan=lifespan)
    app.include_router(router)
    return app


@router.get("/health")
def health(request: Request):
    try:
        with request.app.state.pool.connection() as connection:
            connection.execute("SELECT 1 FROM prediction_logs LIMIT 0")
    except psycopg.Error as error:
        LOGGER.warning("Prediction log readiness check failed: %s", type(error).__name__)
        raise HTTPException(503, "Prediction log database is unavailable") from error
    return {"status": "ok", "model_loaded": True, "database": "ok"}


@router.get("/model-info", response_model=ModelInfo)
def model_info(request: Request):
    model = request.app.state.model
    return ModelInfo(
        model_name=model.name, model_version=model.version, model_uri=model.uri,
        run_id=model.run_id, schema_version=model.schema_version,
        threshold=model.threshold, features=list(model.features),
    )


@router.get("/model-version", response_model=ModelVersion)
def model_version(request: Request):
    model = request.app.state.model
    return ModelVersion(model_name=model.name, model_version=model.version)


@router.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest, request: Request):
    model = request.app.state.model
    probability = model.probability(payload.model_dump(exclude=LOG_FIELDS))
    label = int(probability > model.threshold)
    prediction_id = uuid4()
    try:
        timestamp = record_prediction(
            request.app.state.pool, prediction_id=prediction_id,
            customer_id=payload.customer_id, snapshot_date=payload.snapshot_date,
            model_name=model.name, model_version=model.version, run_id=model.run_id,
            probability=probability, threshold=model.threshold, prediction=label,
        )
    except psycopg.Error as error:
        LOGGER.warning("Prediction log write failed: %s", type(error).__name__)
        raise HTTPException(503, "Could not persist prediction") from error
    return PredictionResponse(
        prediction_id=prediction_id, predicted_at=timestamp,
        probability=probability, prediction=label, model_name=model.name, model_version=model.version,
    )


app = create_app()
