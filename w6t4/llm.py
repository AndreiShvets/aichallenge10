"""Единый вызов локальной модели с замерами: текст, счётчики токенов и время.

Вывод ограничен JSON Schema на уровне декодера (format): синтаксис гарантирован. Содержание
проверяет код и перезапрашивает (rag.py). Ollama отдаёт состав времени запроса — загрузку модели,
обработку промпта и генерацию; по ним считаются скорость и время до первого токена.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from ollama_client import OllamaClient, OllamaError


class LlmError(RuntimeError):
    """Модель не ответила или ответ не удалось прочитать."""


@dataclass(frozen=True)
class Backend:
    """Модель и параметры запроса."""

    model: str
    ollama: OllamaClient | None = None
    num_ctx: int = 4096
    max_tokens: int = 700
    seed: int | None = None
    think: bool | None = None  # None — ключ think в запрос не попадает


@dataclass(frozen=True)
class Completion:
    """Один ответ модели и его цена."""

    text: str
    prompt_tokens: int = 0  # длина всего промпта, включая часть, взятую из кэша префикса
    completion_tokens: int = 0
    seconds: float = 0.0  # весь запрос от отправки до последнего токена
    first_token_seconds: float = 0.0  # от отправки до первого куска текста
    # Время обработки промпта Ollama считает только для части вне кэша префикса, а длину отдаёт всего
    # промпта: делить одно на другое можно лишь там, где кэша не было (bench.summarize).
    prompt_seconds: float = 0.0
    generation_seconds: float = 0.0
    load_seconds: float = 0.0  # больше нуля, только если модель грузилась в этом запросе
    finish_reason: str = ""

    @property
    def tokens_per_s(self) -> float:
        return self.completion_tokens / self.generation_seconds if self.generation_seconds > 0 else 0.0


def complete(backend: Backend, prompt: str, schema: dict[str, Any] | None) -> Completion:
    """Один запрос. schema — JSON Schema или None (свободный текст)."""
    assert backend.ollama is not None
    started = time.monotonic()
    try:
        data = backend.ollama.structured(backend.model, prompt, schema, backend.num_ctx,
                                         backend.max_tokens, backend.seed, backend.think)
    except OllamaError as exc:
        raise LlmError(str(exc)) from exc
    text = (data.get("message") or {}).get("content")
    if not isinstance(text, str):
        raise LlmError(f"В ответе Ollama нет текста: {str(data)[:200]}")
    return Completion(
        text=text,
        prompt_tokens=int(data.get("prompt_eval_count") or 0),
        completion_tokens=int(data.get("eval_count") or 0),
        seconds=time.monotonic() - started,
        first_token_seconds=float(data.get("first_token_seconds") or 0),
        prompt_seconds=int(data.get("prompt_eval_duration") or 0) / 1e9,
        generation_seconds=int(data.get("eval_duration") or 0) / 1e9,
        load_seconds=int(data.get("load_duration") or 0) / 1e9,
        finish_reason=str(data.get("done_reason") or ""),
    )
