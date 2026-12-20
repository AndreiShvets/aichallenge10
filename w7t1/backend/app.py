"""Входная точка сервиса: настройки → индекс и модели → HTTP-сервер и планировщик наблюдателя.

Запуск: python3 app.py. Настройки читаются из окружения (config.py); в контейнере их задаёт compose.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from functools import partial
from typing import Any

from agent import build_agent
from api import serve
from assistant import Assistant, build_assistant
from config import ServiceError, Settings, load_settings
from mailer import Mailer
from observer import Observer
from prometheus import Prometheus
from retrieval import RetrievalError
from scheduler import Scheduler


def _balance(client: Any) -> dict[str, float]:
    return {str(item.get("usage") or ""): float(item.get("value") or 0)
            for item in client.get_balance(client.get_access_token(True))}


def build_scheduler(settings: Settings, assistant: Assistant) -> Scheduler:
    """Наблюдатель: агрегаты из Prometheus, комментарий модели (не в заглушке), письма по настройкам SMTP."""
    backend = None if settings.stub else assistant.cloud
    refresh: Callable[[], dict[str, float]] | None = None
    if not settings.stub and assistant.cloud is not None and assistant.cloud.gigachat is not None:
        refresh = partial(_balance, assistant.cloud.gigachat)
    return Scheduler(settings, Prometheus(settings.prometheus_url), Observer(backend), Mailer(settings), refresh,
                     health=assistant.health)


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        settings = load_settings()
        assistant = build_assistant(settings)
        agent = build_agent(settings, assistant)
    except (ServiceError, RetrievalError) as exc:
        print(f"Ошибка запуска: {exc}", file=sys.stderr)
        return 1
    scheduler = build_scheduler(settings, assistant)
    if settings.scheduler:
        scheduler.start(settings.report_on_start)
    try:
        return serve(settings, assistant, agent)
    finally:
        scheduler.stop()


if __name__ == "__main__":
    sys.exit(main())
