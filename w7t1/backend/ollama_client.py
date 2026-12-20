"""Клиент локальной Ollama: список моделей, эмбеддинги и один запрос к модели с замерами.

Ответ на запрос идёт потоком: так клиент видит момент первого токена. Непоточный ответ
отдаёт только длительности работы сервера, а время до первого токена нужно измерить со стороны
клиента — в него входит и загрузка модели, и обработка промпта.

Отмена закрывает сокет. Ollama останавливает генерацию, как только клиент отключился,
поэтому даже ответ, который никто не читает, не тратит CPU.
"""

from __future__ import annotations

import http.client
import json
import time
from collections.abc import Iterator
from typing import Any
from urllib.parse import urlsplit

from cancel import Cancelled, CancelToken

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


class OllamaClient:
    # Ollama принимает tools и возвращает tool_calls в формате OpenAI.
    supports_functions = True
    tool_style = "openai"

    def __init__(self, url: str = DEFAULT_URL, timeout: float = READ_TIMEOUT) -> None:
        parts = urlsplit(url)
        self.host = parts.hostname or "127.0.0.1"
        self.port = parts.port or 11434
        # Зависший запрос не должен держать пользователя 10 минут: лимит задаёт LOCAL_TIMEOUT (w6: холодный ответ ~70–95 с).
        self.timeout = timeout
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

    def memory_gb(self, model: str) -> float | None:
        """Сколько памяти Ollama держит под эту модель (/api/ps): второй способ замера RAM."""
        for item in self._json("GET", "/api/ps").get("models", []):
            if item.get("name") == model:
                return round((int(item.get("size") or 0) + int(item.get("size_vram") or 0)) / 2**30, 2)
        return None

    def model_info(self, model: str) -> dict[str, Any]:
        """Размер файла модели (/api/tags) и параметры из карточки (/api/show).

        Квантование берётся из карточки, а не из имени тега: тег обещает Q8_0, сверить его некому.
        """
        size = next((int(item.get("size") or 0) for item in self._json("GET", "/api/tags").get("models", [])
                     if item.get("name") == model), 0)
        details = self._json_post("/api/show", {"model": model}).get("details") or {}
        return {"file_gb": round(size / 2**30, 2), "quantization": str(details.get("quantization_level") or ""),
                "parameters": str(details.get("parameter_size") or ""),
                "context_length": int(details.get("context_length") or 0)}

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
                   num_predict: int, seed: int | None = None, think: bool | None = None,
                   keep_alive: str = KEEP_ALIVE) -> dict[str, Any]:
        """Один запрос. Со схемой format ограничивает вывод на уровне декодера, без неё — свободный текст.

        Отдаёт ответ Ollama в том же виде, что непоточный запрос, плюс first_token_seconds —
        время до первого куска текста. Кроме текста нужны счётчики токенов и длительности:
        по ним видно, уместился ли промпт в окно и сколько заняла его обработка.
        """
        options: dict[str, Any] = {"temperature": 0, "num_predict": num_predict, "num_ctx": num_ctx}
        if seed is not None:
            options["seed"] = seed
        body: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "keep_alive": keep_alive,
            "options": options,
        }
        if think is not None:
            # Модели с режимом размышлений тратят лимит вывода на <think>; ключ понимают не все модели,
            # поэтому его посылают только тем, у кого он включён в варианте прогона.
            body["think"] = think
        if schema is not None:
            body["format"] = schema
        started = time.monotonic()
        parts: list[str] = []
        last: dict[str, Any] = {}
        first_token: float | None = None
        for obj in self._lines("/api/chat", body, CancelToken()):
            text = (obj.get("message") or {}).get("content") or ""
            if text:
                parts.append(text)
                if first_token is None:
                    first_token = time.monotonic() - started
            last = obj
        data = dict(last)
        data["message"] = {"role": "assistant", "content": "".join(parts)}
        data["first_token_seconds"] = first_token if first_token is not None else time.monotonic() - started
        return data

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
        """Построчный разбор ответа Ollama. Выходим только по done или по ошибке; без done ответ считаем оборванным.

        Таймаут сокета — пауза между кусками, а не весь ответ: поток может идти минутами, поэтому общий лимит
        (self.timeout) считаем отдельно, иначе зависшая генерация держит запрос до конца.
        """
        deadline = time.monotonic() + self.timeout
        conn, resp = self._open("POST", path, body, token)
        try:
            while True:
                if time.monotonic() > deadline:
                    raise OllamaError(f"локальная модель не успела ответить за {self.timeout:g} с")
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
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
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


def _error_detail(raw: bytes) -> str:
    try:
        return str(json.loads(raw.decode("utf-8")).get("error", raw[:300]))
    except (ValueError, AttributeError):
        return raw[:300].decode("utf-8", errors="replace")
