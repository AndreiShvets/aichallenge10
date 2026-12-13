"""Клиент локальной Ollama: список моделей, потоковый чат, загрузка с замером и отмена из другого потока.

Ответ приводится к формату OpenAI-совместимого чата (choices, usage), как у GigaChat и Veai,
поэтому агентский цикл работает с любым провайдером одинаково.

Отмена закрывает сокет. Ollama останавливает генерацию, как только клиент отключился,
поэтому даже ответ, который никто не читает, не тратит CPU.
"""

from __future__ import annotations

import http.client
import json
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from cancel import Cancelled, CancelToken
from toolcalls import from_provider_message, to_provider_messages

DEFAULT_URL = "http://127.0.0.1:11434"
# Пока длинный промпт обрабатывается на CPU, сервер может молчать минутами; меньший таймаут принял бы это за сбой.
READ_TIMEOUT = 600.0
NS_PER_S = 1e9
DEFAULT_EMBED_MODEL = "nomic-embed-text"
EMBED_BATCH = 16
# Между запросами модель не выгружать: повторный промпт с тем же началом идёт из кэша за доли секунды.
KEEP_ALIVE = "10m"


class OllamaError(RuntimeError):
    """Ollama недоступна, модель не запускается или генерация оборвалась."""


@dataclass(frozen=True)
class Stats:
    """Статистика запроса Ollama: нужна для строки «токенов, ток/с» и для загрузки."""

    prompt_tokens: int
    output_tokens: int
    load_s: float
    eval_s: float
    done_reason: str

    @property
    def tokens_per_s(self) -> float:
        return self.output_tokens / self.eval_s if self.eval_s > 0 else 0.0


class OllamaClient:
    # Ollama принимает tools и возвращает tool_calls в формате OpenAI.
    supports_functions = True
    tool_style = "openai"

    def __init__(self, url: str = DEFAULT_URL) -> None:
        parts = urlsplit(url)
        self.host = parts.hostname or "127.0.0.1"
        self.port = parts.port or 11434
        self.endpoint = f"{self.host}:{self.port}"

    def list_models(self) -> list[str]:
        return [item["name"] for item in self._json("GET", "/api/tags").get("models", [])]

    def chat_models(self) -> list[str]:
        """Модели с возможностью генерировать текст: embedding-модели в диалог не годятся."""
        names = self.list_models()
        return [name for name in names
                if "completion" in self._json_post("/api/show", {"model": name}).get("capabilities", [])]

    def loaded_models(self) -> list[str]:
        return [item["name"] for item in self._json("GET", "/api/ps").get("models", [])]

    def embed(self, texts: list[str], model: str = DEFAULT_EMBED_MODEL) -> list[list[float]]:
        """Вектор каждого текста в том же порядке. Пакетами: один запрос на весь корпус перегружает сервер."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH):
            batch = texts[start:start + EMBED_BATCH]
            data = self._json_post("/api/embed", {"model": model, "input": batch})
            embeddings = data.get("embeddings")
            if not isinstance(embeddings, list) or len(embeddings) != len(batch):
                raise OllamaError(
                    f"Ollama вернула {len(embeddings) if isinstance(embeddings, list) else '?'} "
                    f"векторов на {len(batch)} текстов")
            vectors.extend(embeddings)
        return vectors

    def structured(self, model: str, prompt: str, schema: dict[str, Any] | None, num_ctx: int,
                   num_predict: int, keep_alive: str = KEEP_ALIVE) -> dict[str, Any]:
        """Один запрос. Со схемой format ограничивает вывод на уровне декодера, без неё — свободный текст.

        Отдаёт ответ Ollama целиком: кроме текста нужны счётчики токенов и длительности —
        по ним видно, уместился ли промпт в окно и сколько заняла его обработка.
        """
        body: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "keep_alive": keep_alive,
            "options": {"temperature": 0, "num_predict": num_predict, "num_ctx": num_ctx},
        }
        if schema is not None:
            body["format"] = schema
        return self._json_post("/api/chat", body)

    def preload(self, model: str, token: CancelToken) -> float:
        """Запрос без сообщений: Ollama только грузит веса. load_duration для него не приходит, меряем по часам."""
        started = time.monotonic()
        for _ in self._lines("/api/chat", {"model": model, "messages": [], "stream": False}, token):
            pass
        return time.monotonic() - started

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        token: CancelToken,
        on_text: Callable[[str], None] | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Возвращает ответ в формате проекта. on_text получает куски текста по мере генерации."""
        parts: list[str] = []
        last: dict[str, Any] = {}
        tool_calls: list[dict[str, Any]] = []
        body: dict[str, Any] = {"model": model, "messages": to_provider_messages(messages, ollama=True),
                                "stream": True}
        if tools:
            body["tools"] = tools
        for obj in self._lines("/api/chat", body, token):
            message = obj.get("message") or {}
            text = message.get("content", "")
            if text:
                parts.append(text)
                if on_text is not None:
                    on_text(text)
            # Вызов приходит в своём фрагменте, а последний несёт только done: копим по всем.
            if message.get("tool_calls"):
                tool_calls.extend(message["tool_calls"])
            last = obj
        response = _openai_response("".join(parts), last)
        final_message: dict[str, Any] = {"role": "assistant", "content": "".join(parts)}
        if tool_calls:
            final_message["tool_calls"] = tool_calls
        response["choices"][0]["message"] = from_provider_message(final_message)
        return response

    def unload(self, model: str) -> None:
        for _ in self._lines("/api/generate", {"model": model, "keep_alive": 0}, CancelToken()):
            pass

    def _json(self, method: str, path: str) -> dict[str, Any]:
        conn, resp = self._open(method, path, None, CancelToken())
        try:
            return json.loads(resp.read().decode("utf-8"))
        finally:
            conn.close()

    def _json_post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        conn, resp = self._open("POST", path, body, CancelToken())
        try:
            return json.loads(resp.read().decode("utf-8"))
        finally:
            conn.close()

    def _lines(self, path: str, body: dict[str, Any], token: CancelToken) -> Iterator[dict[str, Any]]:
        """Построчный разбор ответа Ollama. Выходим только по done или по ошибке; без done ответ считаем оборванным."""
        conn, resp = self._open("POST", path, body, token)
        try:
            while True:
                try:
                    raw = resp.readline()
                except (OSError, http.client.HTTPException) as exc:
                    if token.cancelled:
                        raise Cancelled from exc
                    raise OllamaError("связь с Ollama оборвалась во время ответа: генерация прервана") from exc
                if not raw:
                    break
                obj = json.loads(raw.decode("utf-8"))
                if "error" in obj:
                    raise OllamaError(f"Ollama: {obj['error']}")
                yield obj
                if obj.get("done"):
                    return
            if token.cancelled:
                raise Cancelled
            raise OllamaError("ответ оборван: Ollama закрыла соединение до конца генерации")
        finally:
            conn.close()

    def _open(
        self, method: str, path: str, body: dict[str, Any] | None, token: CancelToken
    ) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=READ_TIMEOUT)
        try:
            conn.connect()
            if not token.attach(conn):
                conn.close()
                raise Cancelled
            payload = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
            conn.request(method, path, body=payload, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
        except (OSError, http.client.HTTPException) as exc:
            conn.close()
            if token.cancelled:
                raise Cancelled from exc
            raise OllamaError(
                f"нет связи с Ollama на {self.endpoint}. Если сервер был запущен, он мог упасть "
                "(например, не хватило памяти под модель). Проверьте: ollama serve"
            ) from exc
        if resp.status != 200:
            detail = _error_detail(resp.read())
            conn.close()
            raise OllamaError(f"Ollama ответила HTTP {resp.status}: {detail}")
        return conn, resp


def _openai_response(text: str, last: dict[str, Any]) -> dict[str, Any]:
    """Собирает ответ в формате OpenAI из последнего объекта потока Ollama (он несёт статистику)."""
    return {
        "choices": [{
            "message": {"role": "assistant", "content": text},
            "finish_reason": "length" if last.get("done_reason") == "length" else "stop",
        }],
        "usage": {
            "prompt_tokens": int(last.get("prompt_eval_count") or 0),
            "completion_tokens": int(last.get("eval_count") or 0),
            "precached_prompt_tokens": 0,
        },
    }


def _error_detail(raw: bytes) -> str:
    try:
        return str(json.loads(raw.decode("utf-8")).get("error", raw[:300]))
    except (ValueError, AttributeError):
        return raw[:300].decode("utf-8", errors="replace")
