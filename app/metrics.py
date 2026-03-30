"""
Métricas customizadas com Prometheus

Define contadores, histogramas e gauges para monitoramento da API
"""

from prometheus_client import Counter, Histogram, Gauge

# 🔹 Total de predições realizadas
PREDICTIONS_TOTAL = Counter(
    "iris_predictions_total",
    "Total de predições realizadas",
    ["classe", "user"]
)

# 🔹 Tentativas de login
LOGIN_ATTEMPTS = Counter(
    "login_attempts_total",
    "Total de tentativas de login",
    ["status"]  # success | failure
)

# 🔹 Total de erros da API
ERRORS_TOTAL = Counter(
    "api_errors_total",
    "Total de erros da API",
    ["endpoint", "error_type"]
)

# 🔹 Latência das predições
PREDICTION_LATENCY = Histogram(
    "iris_prediction_latency_seconds",
    "Latência das predições em segundos",
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5]
)

# 🔹 Indica se o modelo está carregado (1 ou 0)
MODEL_LOADED = Gauge(
    "model_loaded",
    "Indica se o modelo está carregado (1) ou não (0)"
)

# 🔹 Confiança média das predições
AVG_CONFIDENCE = Gauge(
    "prediction_avg_confidence",
    "Confiança média das últimas predições"
)