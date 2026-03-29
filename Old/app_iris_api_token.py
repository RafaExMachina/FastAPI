"""
API Iris com autenticação JWT
"""

import os
import pickle
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import jwt

from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field


# ==============================
# CONFIG JWT
# ==============================
SECRET_KEY = os.getenv("JWT_SECRET", "minha-chave-jwt-super-secreta")
ALGORITHM = "HS256"
TOKEN_EXPIRE_MINUTES = 30

security = HTTPBearer()

# ==============================
# USUÁRIOS (mock)
# ==============================
USERS_DB = {
    "admin": {"password": "admin123", "role": "admin"},
    "user": {"password": "user123", "role": "user"},
}


# ==============================
# CONFIG MODELO
# ==============================
MODEL_PATH = "modelo_iris.pkl"
CLASSES_PATH = "classes_iris.pkl"

modelo = None
classes = None
MODELO_CARREGADO = False

try:
    with open(MODEL_PATH, "rb") as f:
        modelo = pickle.load(f)

    with open(CLASSES_PATH, "rb") as f:
        classes = pickle.load(f)

    MODELO_CARREGADO = True

except Exception as e:
    print("Erro ao carregar modelo:", e)


# ==============================
# MODELOS
# ==============================
class IrisRequest(BaseModel):
    sepal_length: float = Field(..., ge=0, le=10)
    sepal_width: float = Field(..., ge=0, le=10)
    petal_length: float = Field(..., ge=0, le=10)
    petal_width: float = Field(..., ge=0, le=10)


class IrisPrediction(BaseModel):
    classe: str
    classe_idx: int


class IrisProbabilities(BaseModel):
    setosa: float
    versicolor: float
    virginica: float


class IrisResponse(BaseModel):
    sucesso: bool
    predicao: IrisPrediction
    probabilidades: IrisProbabilities
    usuario: str


class LoginRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int = TOKEN_EXPIRE_MINUTES * 60


# ==============================
# JWT
# ==============================
def create_token(username: str, role: str) -> str:
    expire = datetime.utcnow() + timedelta(minutes=TOKEN_EXPIRE_MINUTES)

    payload = {
        "sub": username,
        "role": role,
        "exp": expire
    }

    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security)
) -> dict:

    token = credentials.credentials

    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])

        return {
            "username": payload["sub"],
            "role": payload["role"]
        }

    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=401,
            detail="Token expirado"
        )

    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code=401,
            detail="Token inválido"
        )


# ==============================
# FASTAPI
# ==============================
app = FastAPI(
    title="API Iris com JWT",
    description="API protegida com autenticação JWT",
    version="3.0"
)


# ==============================
# ROOT
# ==============================
@app.get("/")
def home():
    return {
        "api": "Iris Classifier",
        "versao": "3.0 (JWT)",
        "modelo_carregado": MODELO_CARREGADO,
        "endpoints": {
            "/login": "Gerar token",
            "/predict": "Protegido (Bearer Token)",
            "/health": "Status"
        }
    }


# ==============================
# LOGIN
# ==============================
@app.post("/login", response_model=TokenResponse, tags=["Auth"])
def login(credentials: LoginRequest):

    user = USERS_DB.get(credentials.username)

    if not user or user["password"] != credentials.password:
        raise HTTPException(
            status_code=401,
            detail="Usuário ou senha incorretos"
        )

    token = create_token(credentials.username, user["role"])

    return TokenResponse(access_token=token)


# ==============================
# HEALTH
# ==============================
@app.get("/health")
def health():
    return {
        "status": "healthy" if MODELO_CARREGADO else "unhealthy"
    }


# ==============================
# PREDICT (🔒 JWT)
# ==============================
@app.post("/predict", response_model=IrisResponse, tags=["Predict"])
def predict(
    payload: IrisRequest,
    current_user: dict = Depends(get_current_user)
):

    if not MODELO_CARREGADO:
        raise HTTPException(
            status_code=503,
            detail="Modelo não carregado"
        )

    features = np.array([[
        payload.sepal_length,
        payload.sepal_width,
        payload.petal_length,
        payload.petal_width
    ]])

    predicao_idx = modelo.predict(features)[0]
    probabilidades = modelo.predict_proba(features)[0]

    return IrisResponse(
        sucesso=True,
        predicao=IrisPrediction(
            classe=classes[predicao_idx],
            classe_idx=int(predicao_idx)
        ),
        probabilidades=IrisProbabilities(
            setosa=round(float(probabilidades[0]), 4),
            versicolor=round(float(probabilidades[1]), 4),
            virginica=round(float(probabilidades[2]), 4)
        ),
        usuario=current_user["username"]
    )