"""
API Iris com:
✔ JWT Auth
✔ Rate Limiting
✔ Modelo ML
"""

import os
import pickle
import time
from datetime import datetime, timedelta
from typing import Optional
from collections import defaultdict, deque

import numpy as np
import jwt

from fastapi import FastAPI, HTTPException, Depends, status, Request
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

# ==============================
# CONFIG JWT
# ==============================
SECRET_KEY = os.getenv("JWT_SECRET", "minha-chave-jwt-super-secreta")
ALGORITHM = "HS256"
TOKEN_EXPIRE_MINUTES = 30

security = HTTPBearer()

# ==============================
# RATE LIMIT CONFIG
# ==============================
REQUEST_LIMIT = 10
WINDOW_SECONDS = 60

request_history = defaultdict(deque)

# ==============================
# USERS (mock)
# ==============================
USERS_DB = {
    "admin": {"password": "admin123", "role": "admin"},
    "user": {"password": "user123", "role": "user"},
}

# ==============================
# LOAD MODEL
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
        raise HTTPException(status_code=401, detail="Token expirado")

    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Token inválido")


# ==============================
# APP
# ==============================
app = FastAPI(
    title="API Iris com JWT + Rate Limit",
    version="4.0"
)

# ==============================
# RATE LIMIT MIDDLEWARE
# ==============================
@app.middleware("http")
async def rate_limiter(request: Request, call_next):

    # 🔥 Identificação por usuário (se logado)
    auth_header = request.headers.get("authorization")

    if auth_header:
        client_id = auth_header
    else:
        client_id = request.client.host

    now = time.time()
    history = request_history[client_id]

    # Remove requisições antigas
    while history and now - history[0] > WINDOW_SECONDS:
        history.popleft()

    # Verifica limite
    if len(history) >= REQUEST_LIMIT:
        retry_after = int(WINDOW_SECONDS - (now - history[0]))

        return JSONResponse(
            status_code=429,
            content={
                "detail": f"Limite excedido: {REQUEST_LIMIT} req/{WINDOW_SECONDS}s",
                "retry_after": retry_after
            }
        )

    history.append(now)

    response = await call_next(request)

    # Headers informativos
    response.headers["X-RateLimit-Limit"] = str(REQUEST_LIMIT)
    response.headers["X-RateLimit-Remaining"] = str(REQUEST_LIMIT - len(history))

    return response


# ==============================
# ROOT
# ==============================
@app.get("/")
def home():
    return {
        "api": "Iris Classifier",
        "versao": "4.0",
        "modelo_carregado": MODELO_CARREGADO,
        "auth": "JWT",
        "rate_limit": f"{REQUEST_LIMIT} req/{WINDOW_SECONDS}s"
    }


# ==============================
# LOGIN
# ==============================
@app.post("/login", response_model=TokenResponse, tags=["Auth"])
def login(credentials: LoginRequest):

    user = USERS_DB.get(credentials.username)

    if not user or user["password"] != credentials.password:
        raise HTTPException(status_code=401, detail="Credenciais inválidas")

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
# PREDICT (PROTEGIDO)
# ==============================
@app.post("/predict", response_model=IrisResponse, tags=["Predict"])
def predict(
    payload: IrisRequest,
    current_user: dict = Depends(get_current_user)
):

    if not MODELO_CARREGADO:
        raise HTTPException(status_code=503, detail="Modelo não carregado")

    features = np.array([[
        payload.sepal_length,
        payload.sepal_width,
        payload.petal_length,
        payload.petal_width
    ]])

    pred_idx = modelo.predict(features)[0]
    probs = modelo.predict_proba(features)[0]

    return IrisResponse(
        sucesso=True,
        predicao=IrisPrediction(
            classe=classes[pred_idx],
            classe_idx=int(pred_idx)
        ),
        probabilidades=IrisProbabilities(
            setosa=round(float(probs[0]), 4),
            versicolor=round(float(probs[1]), 4),
            virginica=round(float(probs[2]), 4)
        ),
        usuario=current_user["username"]
    )