"""Console and rotating-file-safe plain-text logging."""
import logging
from pathlib import Path


def setup_logger(log_path):
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("cil")
    logger.setLevel(logging.INFO)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for handler in [logging.StreamHandler(), logging.FileHandler(log_path, encoding="utf-8")]:
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger
