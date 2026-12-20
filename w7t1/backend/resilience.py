"""Очередь и повтор под нагрузкой: модель медленная или одна на всех, а пользователь не должен ждать вечно.

Gate — семафор с ожиданием ограниченной длины: кто не дождался, получает внятный отказ сразу,
а не висящую вкладку. retry_transient — один повтор на мимолётные сбои (5xx, 429, обрыв связи).
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable
from typing import Any, TypeVar

from config import Settings
from gigachat_client import GigaChatError
from metrics import METRICS
from ollama_client import OllamaError

T = TypeVar("T")

TRANSIENT_MARKERS = ("HTTP 5", "HTTP 429", "Не удалось подключиться", "timed out", "Timeout", "таймаут", "Connection reset",
                     "Remote end closed", "не отвечает")


class BusyError(RuntimeError):
    """Очередь к модели переполнена: пользователь должен повторить позже."""


def is_transient(exc: BaseException) -> bool:
    return any(marker in str(exc) for marker in TRANSIENT_MARKERS)


def retry_transient(fn: Callable[[], T], attempts: int = 2, pause: float = 1.0) -> T:
    """Повторяет вызов при мимолётной ошибке; стабильные ошибки (422, 403) не повторяет."""
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except (GigaChatError, OllamaError) as exc:
            if attempt >= attempts or not is_transient(exc):
                raise
            METRICS.retry("transient")
            time.sleep(pause * attempt)
    raise AssertionError("недостижимо")


class Gate:
    """Не больше parallel одновременных вызовов; остальные ждут не дольше wait секунд."""

    def __init__(self, name: str, parallel: int, wait: float) -> None:
        self.name = name
        self.parallel = max(1, parallel)
        self.wait = wait
        self._semaphore = threading.BoundedSemaphore(self.parallel)

    def __enter__(self) -> "Gate":
        started = time.monotonic()
        if not self._semaphore.acquire(timeout=self.wait):
            METRICS.registry.counter("gate_rejected_total", "Запросы, не дождавшиеся очереди к модели", ("gate",)).add(
                {"gate": self.name}, 1)
            raise BusyError("сервер занят: слишком много одновременных запросов")
        METRICS.registry.histogram("gate_wait_seconds", "Ожидание в очереди к модели", ("gate",),
                                   (0.01, 0.1, 0.5, 1, 2, 5, 10, 20, 30)).observe({"gate": self.name}, time.monotonic() - started)
        return self

    def __exit__(self, *exc: object) -> None:
        self._semaphore.release()

    def __call__(self, fn: Callable[..., T]) -> Callable[..., T]:
        def wrapped(*args: object, **kwargs: object) -> T:
            with self:
                return fn(*args, **kwargs)  # type: ignore[arg-type]
        return wrapped


GATES: dict[str, Gate] = {}


def configure(settings: Settings) -> None:
    """Очереди к моделям из настроек: Ollama на CPU одна (ждём недолго — облако ответит быстрее), облако держит несколько."""
    GATES["ollama"] = Gate("ollama", settings.ollama_parallel, float(settings.ollama_queue_wait))
    GATES["gigachat"] = Gate("gigachat", settings.gigachat_parallel, float(settings.queue_wait_seconds))


def gate(name: str) -> contextlib.AbstractContextManager[Any]:
    """Очередь к модели; без configure() (тесты, заглушка) — просто контекст без ожидания."""
    return GATES[name] if name in GATES else contextlib.nullcontext()
