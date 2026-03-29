"""
Módulo de Autenticação JWT
Responsável por:
✔ Criar token
✔ Validar token
✔ Autenticar usuário
"""

import os
from datetime import datetime, timedelta
from typing import Optional, Dict

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials


# ==============================
# CONFIGURAÇÕES
# ==============================
SECRET_KEY = os.getenv("JWT_SECRET", "dev-secret-change-in-production")
ALGORITHM = "HS256"
TOKEN_EXPIRE_MINUTES = int(os.getenv("TOKEN_EXPIRE_MINUTES", "30"))

security = HTTPBearer()


# ==============================
# BANCO MOCK (substituir em produção)
# ==============================
USERS_DB = {
    "admin": {"password": os.getenv("ADMIN_PASSWORD", "admin123"), "role": "admin"},
    "user": {"password": os.getenv("USER_PASSWORD", "user123"), "role": "user"},
}


# ==============================
# CRIA TOKEN
# ==============================
def create_token(username: str, role: str) -> str:
    expire = datetime.utcnow() + timedelta(minutes=TOKEN_EXPIRE_MINUTES)

    payload = {
        "sub": username,
        "role": role,
        "exp": expire
    }

    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


# ==============================
# VALIDA TOKEN
# ==============================
def decode_token(token: str) -> Dict:
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return payload

    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token expirado. Faça login novamente."
        )

    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token inválido"
        )


# ==============================
# DEPENDENCY FASTAPI
# ==============================
def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security)
) -> Dict:

    token = credentials.credentials
    payload = decode_token(token)

    return {
        "username": payload["sub"],
        "role": payload["role"]
    }


# ==============================
# AUTENTICA USUÁRIO
# ==============================
def authenticate_user(username: str, password: str) -> Optional[Dict]:
    user = USERS_DB.get(username)

    if user and user["password"] == password:
        return {
            "username": username,
            "role": user["role"]
        }

    return None