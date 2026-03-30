import time
import uuid
from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware

from app.logging_config import logger


class LoggingMiddleware(BaseHTTPMiddleware):
    """
    Middleware para logging automático de requisições HTTP.

    Adiciona:
    - trace_id: ID único por requisição
    - latency_ms: tempo de resposta
    - headers de rastreamento
    """

    async def dispatch(self, request: Request, call_next):
        # 🔹 gerar trace_id
        trace_id = str(uuid.uuid4())[:8]
        request.state.trace_id = trace_id

        # 🔹 início da medição
        start_time = time.perf_counter()

        try:
            response = await call_next(request)

        except Exception as e:
            # 🔥 log de erro automático
            logger.exception(
                "request_error",
                extra={
                    "trace_id": trace_id,
                    "method": request.method,
                    "path": request.url.path,
                    "client_ip": request.client.host if request.client else None,
                },
            )
            raise e

        # 🔹 calcular latência
        latency_ms = (time.perf_counter() - start_time) * 1000

        # 🔹 log estruturado
        logger.info(
            "request_completed",
            extra={
                "trace_id": trace_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "latency_ms": round(latency_ms, 2),
                "client_ip": request.client.host if request.client else None,
            },
        )

        # 🔹 headers de resposta (observabilidade)
        response.headers["X-Trace-ID"] = trace_id
        response.headers["X-Response-Time-Ms"] = str(round(latency_ms, 2))

        return response