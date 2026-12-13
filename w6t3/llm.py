"""Единый вызов модели для RAG: локальная Ollama или облако (GigaChat, Veai).

Возвращает одно и то же независимо от провайдера: текст, счётчики токенов и время.
Различие — в том, чем гарантируется формат. Ollama и Veai ограничивают вывод схемой на уровне
декодера (format / response_format json_schema). GigaChat умеет только json_object: JSON
гарантирован, структура — нет. Структуру в любом случае проверяет код и перезапрашивает (rag.py).
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any

from gigachat_client import GigaChatClient, GigaChatError
from ollama_client import OllamaClient, OllamaError
from veai_client import VeaiClient, VeaiError


class LlmError(RuntimeError):
    """Модель не ответила или ответ не удалось прочитать."""


@dataclass(frozen=True)
class Backend:
    """Провайдер, модель и параметры запроса."""

    provider: str  # "ollama", "gigachat" или "veai"
    model: str
    ollama: OllamaClient | None = None
    gigachat: GigaChatClient | None = None
    veai: VeaiClient | None = None
    token: str = ""
    num_ctx: int = 4096
    max_tokens: int = 700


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
    finish_reason: str = ""
    schema_enforced: bool = False

    @property
    def uncached_prompt_tokens(self) -> int:
        """Вход, обработанный заново: по нему входы разных провайдеров сравнимы."""
        return max(0, self.prompt_tokens - self.cached_prompt_tokens)


def complete(backend: Backend, prompt: str, schema: dict[str, Any] | None) -> Completion:
    """Один запрос. schema — JSON Schema или None (свободный текст, нужно гейту)."""
    started = time.monotonic()
    if backend.provider == "ollama":
        return _complete_ollama(backend, prompt, schema, started)
    if backend.provider == "veai":
        return _complete_veai(backend, prompt, schema, started)
    return _complete_gigachat(backend, prompt, schema, started)


def closed_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Схема в строгом режиме OpenAI: в каждом объекте additionalProperties=false.

    Без этого модели OpenAI через шлюз Veai отклоняют запрос с HTTP 400 «Invalid request».
    Прочие вендоры шлюза принимают схему и так.
    """
    result = copy.deepcopy(schema)

    def close(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object":
                node.setdefault("additionalProperties", False)
            for value in node.values():
                close(value)
        elif isinstance(node, list):
            for value in node:
                close(value)

    close(result)
    return result


def _complete_veai(backend: Backend, prompt: str, schema: dict[str, Any] | None,
                   started: float) -> Completion:
    assert backend.veai is not None
    try:
        data = backend.veai.chat(backend.model, prompt, max_tokens=backend.max_tokens, temperature=0,
                                 json_schema=closed_schema(schema) if schema is not None else None)
    except VeaiError as exc:
        raise LlmError(str(exc)) from exc
    choice = (data.get("choices") or [{}])[0]
    text = (choice.get("message") or {}).get("content")
    if not isinstance(text, str):
        raise LlmError(f"В ответе Veai нет текста: {str(data)[:200]}")
    usage = data.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    return Completion(
        text=text,
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        completion_tokens=int(usage.get("completion_tokens") or 0),
        cached_prompt_tokens=int(details.get("cached_tokens") or 0),
        seconds=time.monotonic() - started,
        finish_reason=str(choice.get("finish_reason") or ""),
        # Шлюз ограничивает вывод схемой на уровне провайдера — как Ollama через format.
        schema_enforced=schema is not None,
    )


def _complete_ollama(backend: Backend, prompt: str, schema: dict[str, Any] | None,
                     started: float) -> Completion:
    assert backend.ollama is not None
    try:
        data = backend.ollama.structured(backend.model, prompt, schema, backend.num_ctx,
                                         backend.max_tokens)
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
        data = backend.gigachat.chat_messages(backend.token, body)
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
