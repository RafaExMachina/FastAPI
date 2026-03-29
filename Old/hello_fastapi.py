from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import numpy as np
import pickle
import os


####
# Funcionou! esta sem o artefato pickle
######

# ==============================
# CONFIG
# ==============================
MODEL_PATH = "modelo_iris.pkl"
CLASSES_PATH = "classes_iris.pkl"

# ==============================
# CARREGAMENTO DO MODELO
# ==============================
modelo = None
classes = None
MODELO_CARREGADO = False

try:
    if os.path.exists(MODEL_PATH) and os.path.exists(CLASSES_PATH):
        with open(MODEL_PATH, "rb") as f:
            modelo = pickle.load(f)

        with open(CLASSES_PATH, "rb") as f:
            classes = pickle.load(f)

        MODELO_CARREGADO = True

except Exception as e:
    print("Erro ao carregar modelo:", e)


# ==============================
# MODELOS (REQUEST)
# ==============================
class IrisRequest(BaseModel):
    sepal_length: float = Field(..., example=5.1)
    sepal_width: float = Field(..., example=3.5)
    petal_length: float = Field(..., example=1.4)
    petal_width: float = Field(..., example=0.2)


# ==============================
# MODELOS (RESPONSE)
# ==============================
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
    entrada_recebida: IrisRequest


# ==============================
# FASTAPI
# ==============================
app = FastAPI(
    title="API de Classificação Iris",
    version="2.0"
)


# ==============================
# ROOT
# ==============================
@app.get("/")
def home():
    return {
        "nome": "API de Classificação de Flores Iris",
        "versao": "2.0 FastAPI",
        "descricao": "API para classificar espécies de flores iris",
        "endpoints": {
            "GET /": "Informações da API",
            "GET /health": "Status da API",
            "GET /docs": "Swagger",
            "POST /predict": "Fazer previsão"
        },
        "modelo_carregado": MODELO_CARREGADO
    }


# ==============================
# HEALTH CHECK
# ==============================
@app.get("/health")
def health():
    return {
        "status": "healthy" if MODELO_CARREGADO else "unhealthy",
        "modelo_carregado": MODELO_CARREGADO
    }


# ==============================
# PREDICT
# ==============================
@app.post("/predict", response_model=IrisResponse)
def predict(payload: IrisRequest) -> IrisResponse:

    if not MODELO_CARREGADO:
        raise HTTPException(
            status_code=503,
            detail="Modelo não carregado. Verifique os arquivos .pkl"
        )

    try:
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

            entrada_recebida=payload
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))