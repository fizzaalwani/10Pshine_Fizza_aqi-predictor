"""
src/utils/logger.py
-------------------
Centralised loguru-based logger.
Import `logger` from here in every module.
"""

import sys
from loguru import logger

# Remove default handler and add a clean one
logger.remove()
logger.add(
    sys.stdout,
    colorize=True,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
           "<level>{level: <8}</level> | "
           "<cyan>{name}</cyan>:<cyan>{function}</cyan> — "
           "<level>{message}</level>",
    level="INFO",
)
logger.add(
    "logs/aqi_predictor.log",
    rotation="1 day",
    retention="14 days",
    level="DEBUG",
    enqueue=True,
)

__all__ = ["logger"]
