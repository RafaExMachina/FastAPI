"""
API Iris com JWT - Versão Produção (Observabilidade Completa)
"""

# ==============================
# IMPORTS
# ==============================
import os
import pickle
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Depends, HTTPException
from pydantic import BaseModel, Field

from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_client import make_asgi_app

# Logging
from app.logging_config import setup_logging

# Middleware
from app.middleware import LoggingMiddleware

# Metrics
from app.metrics import (
    PREDICTIONS_TOTAL,
    LOGIN_ATTEMPTS,
    ERRORS_TOTAL,
    PREDICTION_LATENCY,
    MODEL_LOADED,
    AVG_CONFIDENCE,
)

# Auth
from app.auth import (
    create_token,
    get_current_user,
    authenticate_user,
    TOKEN_EXPIRE_MINUTES,
)

# ==============================
# CONFIG
# ==============================
ENVIRONMENT = os.getenv("ENVIRONMENT", "development")
API_VERSION = "4.1.0"

logger = setup_logging(os.getenv("LOG_LEVEL", "INFO"))

# ==============================
# FASTAPI
# ==============================
app = FastAPI(
    title="API Iris com JWT",
    description="API de classificação Iris com observabilidade completa",
    version=API_VERSION,
)

# 🔥 Middleware de logging
app.add_middleware(LoggingMiddleware)

# 🔥 Instrumentação automática (HTTP metrics)
Instrumentator().instrument(app).expose(app)

# 🔥 Endpoint /metrics (extra)
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)

# ==============================
# MODELOS
# ==============================
class LoginRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int


class IrisRequest(BaseModel):
    sepal_length: float = Field(..., ge=0, le=10)
    sepal_width: float = Field(..., ge=0, le=10)
    petal_length: float = Field(..., ge=0, le=10)
    petal_width: float = Field(..., ge=0, le=10)


class IrisResponse(BaseModel):
    sucesso: bool
    classe: str
    probabilidades: dict
    usuario: str


# ==============================
# CARREGAMENTO DO MODELO
# ==============================
MODEL_PATHS = [
    Path("app/models/modelo_iris.pkl"),
    Path("models/modelo_iris.pkl"),
    Path("modelo_iris.pkl"),
]

modelo = None
classes = None

for model_path in MODEL_PATHS:
    if model_path.exists():
        try:
            with open(model_path, "rb") as f:
                modelo = pickle.load(f)

            classes = getattr(modelo, "classes_", ["setosa", "versicolor", "virginica"])

            logger.info(f"Modelo carregado de: {model_path}")
            break
        except Exception as e:
            logger.error(f"Erro ao carregar modelo: {e}")

MODELO_OK = modelo is not None

# 🔥 métrica do modelo
MODEL_LOADED.set(1 if MODELO_OK else 0)

# ==============================
# ROOT
# ==============================
@app.get("/")
def home():
    return {
        "api": "Iris Classifier",
        "versao": API_VERSION,
        "ambiente": ENVIRONMENT,
        "modelo_carregado": MODELO_OK,
        "docs": "/docs",
        "metrics": "/metrics",
        "health": "/health",
    }


# ==============================
# HEALTH
# ==============================
@app.get("/health")
def health():
    return {
        "status": "healthy" if MODELO_OK else "degraded",
        "modelo": MODELO_OK,
        "ambiente": ENVIRONMENT,
        "version": API_VERSION,
    }


# ==============================
# LOGIN
# ==============================
@app.post("/login", response_model=TokenResponse)
def login(credentials: LoginRequest):

    user = authenticate_user(credentials.username, credentials.password)

    if not user:
        LOGIN_ATTEMPTS.labels(status="failure").inc()

        logger.warning(f"Login falhou: {credentials.username}")

        raise HTTPException(status_code=401, detail="Usuário ou senha incorretos")

    LOGIN_ATTEMPTS.labels(status="success").inc()

    token = create_token(user["username"], user["role"])

    logger.info(f"Login sucesso: {user['username']}")

    return TokenResponse(
        access_token=token,
        expires_in=TOKEN_EXPIRE_MINUTES * 60,
    )


# ==============================
# ME
# ==============================
@app.get("/me")
def get_me(current_user: dict = Depends(get_current_user)):
    return current_user


# ==============================
# PREDICT
# ==============================
@app.post("/predict", response_model=IrisResponse)
def predict(
    payload: IrisRequest,
    current_user: dict = Depends(get_current_user),
):

    if not MODELO_OK:
        raise HTTPException(status_code=503, detail="Modelo não disponível")

    start_time = time.time()

    try:
        features = np.array([[
            payload.sepal_length,
            payload.sepal_width,
            payload.petal_length,
            payload.petal_width,
        ]])

        pred_idx = modelo.predict(features)[0]
        probs = modelo.predict_proba(features)[0]

        classe = classes[pred_idx]

        # 🔥 métricas
        PREDICTIONS_TOTAL.labels(
            classe=classe,
            user=current_user["username"]
        ).inc()

        latency = time.time() - start_time
        PREDICTION_LATENCY.observe(latency)

        avg_conf = float(np.mean(probs))
        AVG_CONFIDENCE.set(avg_conf)

        logger.info(f"Predição: {classe} por {current_user['username']}")

        return IrisResponse(
            sucesso=True,
            classe=classe,
            probabilidades={
                classes[i]: round(float(p), 4)
                for i, p in enumerate(probs)
            },
            usuario=current_user["username"],
        )

    except Exception as e:
        ERRORS_TOTAL.labels(
            endpoint="/predict",
            error_type=type(e).__name__,
        ).inc()

        logger.error(f"Erro na predição: {e}")

        raise HTTPException(status_code=500, detail=str(e))