import logging
import sys
from datetime import datetime
from pythonjsonlogger import jsonlogger


class CustomJsonFormatter(jsonlogger.JsonFormatter):
    """
    Formatter customizado que adiciona campos extras ao log JSON.
    """

    def add_fields(self, log_record, record, message_dict):
        super().add_fields(log_record, record, message_dict)

        log_record["timestamp"] = datetime.utcnow().isoformat() + "Z"
        log_record["level"] = record.levelname
        log_record["service"] = "api-iris"
        log_record["logger"] = record.name

        if not log_record.get("message"):
            log_record["message"] = record.getMessage()


def setup_logging(level: str = "INFO") -> logging.Logger:
    """
    Configura e retorna um logger com formato JSON.

    Args:
        level: Nível mínimo de log (DEBUG, INFO, WARNING, ERROR)

    Returns:
        Logger configurado em JSON
    """

    logger = logging.getLogger("api")

    # evita duplicação de logs
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    handler = logging.StreamHandler(sys.stdout)

    formatter = CustomJsonFormatter(
        "%(timestamp)s %(level)s %(name)s %(message)s"
    )

    handler.setFormatter(formatter)

    logger.addHandler(handler)
    logger.propagate = False

    return logger


# instância global
logger = setup_logging()