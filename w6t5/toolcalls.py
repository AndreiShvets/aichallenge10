"""Перевод вызовов инструментов между форматом проекта и форматом OpenAI (Ollama, Veai).

Внутри проекта обмен как у GigaChat: `message.function_call` и роль `function`.
Ollama и Veai работают в формате OpenAI: `tools`, `message.tool_calls` и роль `tool`.
Без этого слоя агентский цикл пришлось бы дублировать под каждого провайдера.
"""

from __future__ import annotations

import json
from typing import Any


def openai_tools(tools: tuple[Any, ...]) -> list[dict[str, Any]]:
    """Схемы инструментов в форме OpenAI: обёртка type/function вокруг тех же полей."""
    return [{"type": "function", "function": tool.schema()} for tool in tools]


def to_provider_messages(messages: list[dict[str, Any]], ollama: bool) -> list[dict[str, Any]]:
    """Сообщения проекта в форму провайдера.

    ollama=True — `tool_name` у роли tool, аргументы объектом;
    иначе (OpenAI/Veai) — `tool_call_id` и аргументы строкой JSON.
    """
    result: list[dict[str, Any]] = []
    for message in messages:
        role = message.get("role")
        call = message.get("function_call")
        if role == "assistant" and call:
            name = str(call.get("name", ""))
            arguments = call.get("arguments") or {}
            if ollama:
                result.append({
                    "role": "assistant",
                    "content": message.get("content") or "",
                    "tool_calls": [{"function": {"name": name, "arguments": arguments}}],
                })
            else:
                result.append({
                    "role": "assistant",
                    "content": message.get("content") or None,
                    "tool_calls": [{
                        "id": call_id(name),
                        "type": "function",
                        "function": {"name": name,
                                     "arguments": json.dumps(arguments, ensure_ascii=False)},
                    }],
                })
            continue
        if role == "function":
            name = str(message.get("name", ""))
            content = message.get("content") or ""
            if ollama:
                result.append({"role": "tool", "tool_name": name, "content": content})
            else:
                result.append({"role": "tool", "tool_call_id": call_id(name), "content": content})
            continue
        result.append({key: value for key, value in message.items() if key != "function_call"})
    return result


def call_id(name: str) -> str:
    """Идентификатор вызова: имя инструмента уникально на шаг, этого достаточно для связи с результатом."""
    return f"call_{name}"


def from_provider_message(message: dict[str, Any]) -> dict[str, Any]:
    """Ответ провайдера в формат проекта: content и первый tool_call как function_call.

    Берём только первый вызов: цикл проекта последовательный, по одному шагу.
    """
    converted: dict[str, Any] = {"role": "assistant", "content": message.get("content") or ""}
    calls = message.get("tool_calls") or []
    if calls:
        function = calls[0].get("function") or {}
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = {}
        converted["function_call"] = {"name": str(function.get("name", "")),
                                      "arguments": arguments or {}}
    return converted
