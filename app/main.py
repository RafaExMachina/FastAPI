"""
API Iris com JWT - Versão Produção (Modularizada)
Pronta para deploy em container/cloud
"""

# ==============================
# IMPORTS
# ==============================
import os
import pickle
import logging
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Depends, HTTPException
from pydantic import BaseModel, Field

# Auth (modularizado)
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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)

# ==============================
# MODELOS (REQUEST / RESPONSE)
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

            # tenta carregar classes junto
            try:
                classes = modelo.classes_
            except:
                classes = ["setosa", "versicolor", "virginica"]

            logger.info(f"Modelo carregado de: {model_path}")
            break
        except Exception as e:
            logger.error(f"Erro ao carregar modelo: {e}")

MODELO_OK = modelo is not None

if not MODELO_OK:
    logger.warning("Modelo NÃO encontrado! API iniciará sem predição")

# ==============================
# FASTAPI
# ==============================
app = FastAPI(
    title="API Iris com JWT",
    description="API de classificação Iris com autenticação JWT (produção-ready)",
    version="4.0.0"
)

# ==============================
# ROOT
# ==============================
@app.get("/")
def home():
    return {
        "api": "Iris Classifier",
        "versao": "4.0.0",
        "ambiente": ENVIRONMENT,
        "modelo_carregado": MODELO_OK,
        "docs": "/docs"
    }

# ==============================
# HEALTH CHECK
# ==============================
@app.get("/health")
def health():
    return {
        "status": "healthy" if MODELO_OK else "degraded",
        "modelo": MODELO_OK,
        "ambiente": ENVIRONMENT
    }

# ==============================
# LOGIN (JWT)
# ==============================
@app.post("/login", response_model=TokenResponse)
def login(credentials: LoginRequest):
    """
    Autentica usuário e retorna token JWT
    """
    user = authenticate_user(credentials.username, credentials.password)

    if not user:
        logger.warning(f"Login falhou para: {credentials.username}")
        raise HTTPException(
            status_code=401,
            detail="Usuário ou senha incorretos"
        )

    token = create_token(user["username"], user["role"])

    logger.info(f"Login bem-sucedido: {user['username']}")

    return TokenResponse(
        access_token=token,
        expires_in=TOKEN_EXPIRE_MINUTES * 60
    )

# ==============================
# USUÁRIO ATUAL
# ==============================
@app.get("/me")
def get_me(current_user: dict = Depends(get_current_user)):
    return current_user

# ==============================
# PREDICT (PROTEGIDO)
# ==============================
@app.post("/predict", response_model=IrisResponse)
def predict(
    payload: IrisRequest,
    current_user: dict = Depends(get_current_user)
):
    """
    Endpoint protegido por JWT
    """

    if not MODELO_OK:
        raise HTTPException(
            status_code=503,
            detail="Modelo não disponível"
        )

    try:
        features = np.array([[
            payload.sepal_length,
            payload.sepal_width,
            payload.petal_length,
            payload.petal_width
        ]])

        pred_idx = modelo.predict(features)[0]
        probs = modelo.predict_proba(features)[0]

        classe = classes[pred_idx]

        logger.info(f"Predicao: {classe} por {current_user['username']}")

        return IrisResponse(
            sucesso=True,
            classe=classe,
            probabilidades={
                classes[i]: round(float(p), 4)
                for i, p in enumerate(probs)
            },
            usuario=current_user["username"]
        )

    except Exception as e:
        logger.error(f"Erro na predicao: {e}")
        raise HTTPException(status_code=500, detail=str(e))