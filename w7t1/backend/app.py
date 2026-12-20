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
from cache import AnswerCache
from config import ServiceError, Settings, load_settings
from limits import Limiter
from llm import Backend
from mailer import Mailer
from metrics import METRICS
from observer import Observer
from prometheus import Prometheus
from resilience import configure as configure_gates
from retrieval import RetrievalError
from scheduler import Scheduler


def _balance(client: Any) -> dict[str, float]:
    return {str(item.get("usage") or ""): float(item.get("value") or 0)
            for item in client.get_balance(client.get_access_token(True))}


def narrative_backend(settings: Settings, assistant: Assistant) -> Backend | None:
    """Кто пишет комментарии к сводкам: локальная модель (бесплатна) или облако; заглушка — без комментария."""
    if settings.stub:
        return None
    if settings.narrative_model == "local" and assistant.ollama is not None:
        return Backend("ollama", settings.local_model, ollama=assistant.ollama, num_ctx=2048, max_tokens=300)
    return assistant.cloud


def build_scheduler(settings: Settings, assistant: Assistant) -> Scheduler:
    """Наблюдатель: агрегаты из Prometheus, комментарий модели, письма по настройкам SMTP."""
    refresh: Callable[[], dict[str, float]] | None = None
    if not settings.stub and assistant.cloud is not None and assistant.cloud.gigachat is not None:
        refresh = partial(_balance, assistant.cloud.gigachat)
    return Scheduler(settings, Prometheus(settings.prometheus_url), Observer(narrative_backend(settings, assistant)),
                     Mailer(settings), refresh, health=assistant.health)


def build_limiter(settings: Settings) -> Limiter:
    """Лимиты расхода; дневной бюджет подпитывается из метрик обращений к облаку (локальная модель бесплатна)."""
    limiter = Limiter(settings.rate_limit_per_hour, settings.daily_token_budget, settings.report_tz_offset)
    local = {settings.local_model, settings.embed_model}
    METRICS.on_model_call = lambda model, tokens: None if model in local else limiter.add_tokens(model, tokens)
    return limiter


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        settings = load_settings()
        assistant = build_assistant(settings)
        cache = AnswerCache[dict[str, Any]](settings.cache_max, float(settings.cache_ttl), settings.cache_enabled)
        agent = build_agent(settings, assistant, cache)
    except (ServiceError, RetrievalError) as exc:
        print(f"Ошибка запуска: {exc}", file=sys.stderr)
        return 1
    configure_gates(settings)
    limiter = build_limiter(settings)
    scheduler = build_scheduler(settings, assistant)
    if settings.scheduler:
        scheduler.start(settings.report_on_start)
    try:
        return serve(settings, assistant, agent, cache=cache, limiter=limiter)
    finally:
        scheduler.stop()


if __name__ == "__main__":
    sys.exit(main())
