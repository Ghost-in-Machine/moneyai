"""Structured (JSON-lines) logging with secret redaction."""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

REDACTED = "***REDACTED***"
_SECRET_VALUES: set[str] = set()
_SENSITIVE_KEY = re.compile(r"(pass(word|wd)?|secret|token|api[_-]?key|private[_-]?key|login|account[_-]?number)", re.I)
_KV_PATTERN = re.compile(r"(?i)\b(password|passwd|secret|token|api[_-]?key|login)\b(\s*[=:]\s*)([^\s,;}\]]+)")


def register_secret(value: str | None) -> None:
    """Make sure ``value`` is scrubbed from every future log line."""
    if value and len(value) >= 3:
        _SECRET_VALUES.add(value)


def redact_text(text: str) -> str:
    for s in sorted(_SECRET_VALUES, key=len, reverse=True):
        text = text.replace(s, REDACTED)
    return _KV_PATTERN.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", text)


def redact(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: (REDACTED if _SENSITIVE_KEY.search(str(k)) else redact(v)) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [redact(v) for v in obj]
    if isinstance(obj, str):
        return redact_text(obj)
    return obj


class JsonRedactingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {"ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
                   "level": record.levelname, "logger": record.name,
                   "msg": redact_text(record.getMessage())}
        ctx = getattr(record, "ctx", None)
        if ctx:
            payload["ctx"] = redact(ctx)
        if record.exc_info:
            payload["exc"] = redact_text(self.formatException(record.exc_info))
        return json.dumps(payload, default=str)


def setup_logging(log_dir: str | Path = "logs", level: str = "INFO", console: bool = True,
                  name: str = "ict_bot") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False
    for h in list(logger.handlers):
        logger.removeHandler(h)
        h.close()
    fmt = JsonRedactingFormatter()
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    fh = RotatingFileHandler(Path(log_dir) / f"{name}.log", maxBytes=5_000_000, backupCount=3,
                             encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    if console:
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        logger.addHandler(ch)
    return logger


def get_logger(name: str = "ict_bot") -> logging.Logger:
    return logging.getLogger(name)
