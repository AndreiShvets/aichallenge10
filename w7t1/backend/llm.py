"""Единый вызов модели для ответа на вопрос: локальная Ollama, облако GigaChat или заглушка.

Возвращает одно и то же независимо от провайдера: текст, счётчики токенов и время.
Различие — в том, чем гарантируется формат. Ollama ограничивает вывод схемой на уровне
декодера (format). GigaChat умеет только json_object: JSON гарантирован, структура — нет.
Структуру в любом случае проверяет код и перезапрашивает (rag.py).

Заглушка (provider="stub") нужна там, где моделей нет: тесты и CI. Она отвечает цитатой
из первого фрагмента промпта, то есть так, как должна была бы настоящая модель, и проходит
проверку — поэтому без моделей проверяется весь конвейер, кроме самих моделей.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

from gigachat_client import GigaChatClient, GigaChatError
from metrics import METRICS
from ollama_client import OllamaClient, OllamaError
from resilience import BusyError, gate, retry_transient

FIRST_FRAGMENT = re.compile(r"\[1\] Источник: [^\n]*\n([^\n]*)")


class LlmError(RuntimeError):
    """Модель не ответила или ответ не удалось прочитать."""


@dataclass(frozen=True)
class Backend:
    """Провайдер, модель и параметры запроса."""

    provider: str  # "ollama", "gigachat" или "stub"
    model: str
    ollama: OllamaClient | None = None
    gigachat: GigaChatClient | None = None
    num_ctx: int = 4096
    max_tokens: int = 700

    def probe(self) -> str | None:
        """Готовность провайдера без генерации: None — готов, иначе причина."""
        if self.gigachat is None:
            return None  # локальная модель проверяется списком моделей, заглушке проверка не нужна
        try:
            # «Ключ задан» и «ключ работает» — разные вещи; авторизация бесплатна и кэшируется клиентом.
            self.gigachat.get_access_token(True)
            return None
        except (GigaChatError, OSError) as exc:
            return f"облако не авторизуется: {str(exc)[:120]}"


@dataclass(frozen=True)
class Completion:
    """Один ответ модели и его цена."""

    text: str
    prompt_tokens: int = 0  # полный размер промпта, включая часть из кэша
    completion_tokens: int = 0
    cached_prompt_tokens: int = 0  # сколько токенов промпта взято из кэша префикса
    seconds: float = 0.0
    # Составляющие знает только Ollama; у облака есть лишь общее время.
    prompt_seconds: float = 0.0
    generation_seconds: float = 0.0
    load_seconds: float = 0.0
    first_token_seconds: float = 0.0
    finish_reason: str = ""
    schema_enforced: bool = False

    @property
    def tokens_per_s(self) -> float:
        """Скорость генерации; ноль, если провайдер её не сообщает."""
        return self.completion_tokens / self.generation_seconds if self.generation_seconds > 0 else 0.0


def complete(backend: Backend, prompt: str, schema: dict[str, Any] | None) -> Completion:
    """Один запрос. schema — JSON Schema или None (свободный текст)."""
    started = time.monotonic()
    try:
        if backend.provider == "ollama":
            result = _complete_ollama(backend, prompt, schema, started)
        elif backend.provider == "gigachat":
            result = _complete_gigachat(backend, prompt, schema, started)
        elif backend.provider == "stub":
            return _complete_stub(prompt, started)
        else:
            raise LlmError(f"Неизвестный провайдер: {backend.provider}")
    except BusyError:
        # Отказ очереди — не ошибка модели: отдельный исход в метриках, доля ошибок не растёт от нагрузки.
        if backend.provider == "ollama":
            raise LlmError("локальная модель занята другими запросами") from None  # rag пойдёт в облако
        METRICS.record_model(backend.provider, backend.model, None, time.monotonic() - started, "busy")
        raise  # облако переполнено — api.py ответит 503 «занято»
    except LlmError:
        if backend.provider != "stub":
            METRICS.record_model(backend.provider, backend.model, None, time.monotonic() - started, "error")
        raise
    METRICS.record_model(backend.provider, backend.model,
                         {"prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens,
                          "cached_prompt_tokens": result.cached_prompt_tokens}, result.seconds, "ok")
    return result


def _complete_ollama(backend: Backend, prompt: str, schema: dict[str, Any] | None,
                     started: float) -> Completion:
    assert backend.ollama is not None
    try:
        with gate("ollama"):
            data = backend.ollama.structured(backend.model, prompt, schema, backend.num_ctx, backend.max_tokens)
    except OllamaError as exc:
        raise LlmError(str(exc)) from exc
    message = data.get("message") or {}
    text = message.get("content")
    if not isinstance(text, str):
        raise LlmError(f"В ответе Ollama нет текста: {str(data)[:200]}")
    return Completion(
        text=text,
        prompt_tokens=int(data.get("prompt_eval_count") or 0),
        completion_tokens=int(data.get("eval_count") or 0),
        cached_prompt_tokens=int(data.get("prompt_eval_cached_count") or 0),
        seconds=time.monotonic() - started,
        prompt_seconds=int(data.get("prompt_eval_duration") or 0) / 1e9,
        generation_seconds=int(data.get("eval_duration") or 0) / 1e9,
        load_seconds=int(data.get("load_duration") or 0) / 1e9,
        first_token_seconds=float(data.get("first_token_seconds") or 0.0),
        finish_reason=str(data.get("done_reason") or ""),
        schema_enforced=schema is not None,
    )


def _complete_gigachat(backend: Backend, prompt: str, schema: dict[str, Any] | None,
                       started: float) -> Completion:
    assert backend.gigachat is not None
    body: dict[str, Any] = {
        "model": backend.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": backend.max_tokens,
    }
    if schema is not None:
        # Строгую схему GigaChat отклоняет (HTTP 400), поэтому только режим JSON.
        body["response_format"] = {"type": "json_object"}
    try:
        # Токен берётся перед каждым запросом: клиент сам берёт его из кэша, пока не истёк.
        token = backend.gigachat.get_access_token(True)
        with gate("gigachat"):
            data = retry_transient(lambda: backend.gigachat.chat_messages(token, body), attempts=3, pause=3.0)
    except GigaChatError as exc:
        raise LlmError(str(exc)) from exc
    choice = (data.get("choices") or [{}])[0]
    text = (choice.get("message") or {}).get("content")
    if not isinstance(text, str):
        raise LlmError(f"В ответе GigaChat нет текста: {str(data)[:200]}")
    usage = data.get("usage") or {}
    # GigaChat считает во входе только то, что обработал заново, а кэш префикса отдаёт отдельно.
    # Ollama в prompt_eval_count отдаёт весь промпт; приводим к одной семантике — полный размер.
    cached = int(usage.get("precached_prompt_tokens") or 0)
    fresh = int(usage.get("prompt_tokens") or 0)
    return Completion(
        text=text,
        prompt_tokens=fresh + cached,
        completion_tokens=int(usage.get("completion_tokens") or 0),
        cached_prompt_tokens=cached,
        seconds=time.monotonic() - started,
        finish_reason=str(choice.get("finish_reason") or ""),
        schema_enforced=False,
    )


def _complete_stub(prompt: str, started: float) -> Completion:
    """Ответ, который прошла бы проверка: первая строка первого фрагмента — и ответ, и цитата."""
    match = FIRST_FRAGMENT.search(prompt)
    quote = match.group(1).strip() if match else ""
    if quote:
        parsed: dict[str, Any] = {"found": True, "answer": quote, "sources": [{"n": 1, "quote": quote}]}
    else:
        parsed = {"found": False, "answer": "", "sources": []}
    text = json.dumps(parsed, ensure_ascii=False)
    return Completion(text=text, seconds=time.monotonic() - started, finish_reason="stop")
