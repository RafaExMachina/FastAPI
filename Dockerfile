# ==============================
# Dockerfile - API Iris com JWT
# ==============================

FROM python:3.11-slim

WORKDIR /app

# Copia dependências primeiro (melhor cache)
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Copia aplicação
COPY . .

# Porta padrão
EXPOSE 8000

# Comando de execução
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
