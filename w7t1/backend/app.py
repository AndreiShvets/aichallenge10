"""Входная точка сервиса: настройки → индекс и модели → HTTP-сервер.

Запуск: python3 app.py. Настройки читаются из окружения (config.py); в контейнере их задаёт compose.
"""

from __future__ import annotations

import sys

from api import serve
from assistant import build_assistant
from config import ServiceError, load_settings
from retrieval import RetrievalError


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        settings = load_settings()
        assistant = build_assistant(settings)
    except (ServiceError, RetrievalError) as exc:
        print(f"Ошибка запуска: {exc}", file=sys.stderr)
        return 1
    return serve(settings, assistant)


if __name__ == "__main__":
    sys.exit(main())
