import logging

from app.core.config import settings

logger = logging.getLogger("rag-assistant")

if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    )
    logger.addHandler(handler)

logger.setLevel(settings.LOG_LEVEL.upper())
logger.propagate = False