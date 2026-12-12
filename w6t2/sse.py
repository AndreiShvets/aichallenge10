"""Разбор потока Server-Sent Events, общий для GigaChat и Veai.

Оба шлюза шлют `data: {...}` строками и завершают `data: [DONE]`. Комментарии `: keep-alive`
Veai присылает, чтобы соединение не закрыли по простою; их пропускаем.
Вызовы инструментов в потоке приходят фрагментами `delta.tool_calls` и склеиваются по `index`.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from typing import Any


class StreamError(RuntimeError):
    """Поток оборвался или пришёл не в том формате."""


def collect_sse(lines: Iterable[bytes], on_text: Callable[[str], None] | None) -> dict[str, Any]:
    """Собирает ответ в формат OpenAI из потока: текст копится и отдаётся по кускам.

    Берём первый choice: в этом проекте всегда один ответ. Поля `usage`, `finish_reason`
    и `function_call` приходят в последнем или почти последнем фрагменте, поэтому
    храним последние значения, а не первые.
    """
    text_parts: list[str] = []
    message: dict[str, Any] = {"role": "assistant"}
    finish_reason = ""
    usage: dict[str, Any] = {}
    tool_calls: dict[int, dict[str, Any]] = {}
    done = False
    for raw in lines:
        line = raw.decode("utf-8", "replace").strip()
        if not line or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            continue
        payload = line[len("data:"):].strip()
        if payload == "[DONE]":
            done = True
            break
        try:
            chunk = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise StreamError(f"фрагмент потока не разобран: {payload[:200]!r}") from exc
        if chunk.get("usage"):
            usage = chunk["usage"]
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            text = delta.get("content") or ""
            if text:
                text_parts.append(text)
                if on_text is not None:
                    on_text(text)
            if delta.get("function_call"):
                message["function_call"] = delta["function_call"]
            for call in delta.get("tool_calls") or []:
                # Фрагменты одного вызова склеиваются по index: сначала имя, потом куски arguments.
                slot = tool_calls.setdefault(int(call.get("index", 0)),
                                             {"function": {"name": "", "arguments": ""}})
                function = call.get("function") or {}
                if function.get("name"):
                    slot["function"]["name"] = function["name"]
                if function.get("arguments"):
                    slot["function"]["arguments"] += function["arguments"]
            if choice.get("finish_reason"):
                finish_reason = str(choice["finish_reason"])
    if not done and not finish_reason:
        raise StreamError("ответ оборван: поток закрыт до конца генерации")
    message["content"] = "".join(text_parts)
    if tool_calls:
        message["tool_calls"] = [tool_calls[index] for index in sorted(tool_calls)]
    return {
        "choices": [{"message": message, "finish_reason": finish_reason or "stop"}],
        "usage": usage,
    }
