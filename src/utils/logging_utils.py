"""
Centralised logging configuration for ai-table-reasoning.

All modules should obtain their logger via::

    from src.utils.logging_utils import get_logger
    log = get_logger(__name__)

This keeps log format and level consistent regardless of whether the
code is invoked through Hydra, pytest, or a plain Python script.
"""
import logging
import sys
from typing import Optional


_LOG_FORMAT = (
    "%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d | %(message)s"
)
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_ROOT_CONFIGURED = False


def configure_root_logger(level: int = logging.INFO) -> None:
    """Configure the root logger with a consistent format.

    Idempotent: calling this multiple times has no additional effect.

    Args:
        level: Logging level to apply to the root logger (default INFO).
    """
    global _ROOT_CONFIGURED  # noqa: PLW0603
    if _ROOT_CONFIGURED:
        return

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))

    root = logging.getLogger()
    root.setLevel(level)
    root.addHandler(handler)

    # Silence overly verbose third-party loggers
    for noisy_lib in ("transformers", "datasets", "urllib3", "filelock"):
        logging.getLogger(noisy_lib).setLevel(logging.WARNING)

    _ROOT_CONFIGURED = True


def get_logger(name: str, level: Optional[int] = None) -> logging.Logger:
    """Return a named logger, configuring the root logger on first call.

    Args:
        name: Logger name (pass ``__name__`` from the calling module).
        level: Optional per-logger override level.

    Returns:
        A configured :class:`logging.Logger` instance.

    Example:
        >>> log = get_logger(__name__)
        >>> log.info("DataModule initialised with %d samples.", n)
    """
    configure_root_logger()
    logger = logging.getLogger(name)
    if level is not None:
        logger.setLevel(level)
    return logger
