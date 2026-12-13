"""Единый вызов модели: локальная Ollama или облако через сервер-шлюз.

Оба пути возвращают одно и то же — текст, счётчики токенов и время, — поэтому проверка и перезапрос
(rag.py) работают с любым провайдером одинаково. Ключ облака клиент не знает: он показывает шлюзу
токен сессии. Ошибки разделены по смыслу, чтобы конвейер знал, что делать дальше:
  - шлюз не отвечает → работать как в офлайне;
  - шлюз не пропустил данные → ответ остаётся локальным;
  - облако не ответило → сообщить об этом, не подменяя ответ.
"""

from __future__ import annotations

import http.client
import json
import socket
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from ollama_client import OllamaClient, OllamaError

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_GATEWAY = "http://127.0.0.1:8765"
DEFAULT_TOKEN_FILE = PROJECT_DIR / ".gateway" / "session.token"
# Пока идёт облачный запрос (у Veai — десятки секунд), клиент ждёт; на проверку связи — две секунды.
READ_TIMEOUT = 600.0
HEALTH_TIMEOUT = 2.0
CLOUD_PROVIDERS = ("gigachat", "veai")


class LlmError(RuntimeError):
    """Модель не ответила или ответ не удалось прочитать."""


class GatewayUnreachable(LlmError):
    """Шлюз не отвечает или нет токена сессии: клиент работает как в офлайне."""


class GatewayBlocked(LlmError):
    """Шлюз не пропустил данные в облако: они остаются на устройстве."""

    def __init__(self, message: str, reasons: list[str]) -> None:
        super().__init__(message)
        self.reasons = reasons


class CloudUnavailable(LlmError):
    """Шлюз работает, но облако не ответило."""


class _UnixConnection(http.client.HTTPConnection):
    """HTTP через сокет в файловой системе: так клиент достигает шлюза в изолированной сети."""

    def __init__(self, path: str, timeout: float) -> None:
        super().__init__("localhost", timeout=timeout)
        self._path = path

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self._path)


class GatewayClient:
    """Клиент шлюза: адрес (http://host:port или unix:/путь) и файл с токеном сессии."""

    def __init__(self, url: str = DEFAULT_GATEWAY, token_file: Path = DEFAULT_TOKEN_FILE) -> None:
        self.url = url
        self.unix_path = url[len("unix:"):] if url.startswith("unix:") else None
        parts = urlsplit(url)
        self.host = parts.hostname or "127.0.0.1"
        self.port = parts.port or 8765
        self.token_file = token_file

    def _open(self, timeout: float) -> http.client.HTTPConnection:
        if self.unix_path is not None:
            return _UnixConnection(self.unix_path, timeout)
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout)

    def token(self) -> str:
        try:
            token = self.token_file.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise GatewayUnreachable(f"нет токена сессии {self.token_file}: запустите gateway.py") from exc
        if not token:
            raise GatewayUnreachable(f"файл токена {self.token_file} пуст: перезапустите gateway.py")
        return token

    def _request(self, method: str, path: str, body: dict[str, Any] | None, timeout: float) -> tuple[int, Any]:
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        connection = self._open(timeout)
        try:
            headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.token()}"}
            connection.request(method, path, body=payload, headers=headers)
            response = connection.getresponse()
            raw = response.read()
        except (OSError, http.client.HTTPException) as exc:
            raise GatewayUnreachable(f"шлюз не отвечает ({self.url}): {exc}") from exc
        finally:
            connection.close()
        try:
            return response.status, json.loads(raw.decode("utf-8"))
        except ValueError:
            return response.status, {"error": raw[:200].decode("utf-8", errors="replace")}

    def health(self) -> dict[str, Any] | None:
        """Состояние шлюза или None, если он недоступен."""
        try:
            status, data = self._request("GET", "/health", None, HEALTH_TIMEOUT)
        except GatewayUnreachable:
            return None
        if status != 200 or not isinstance(data, dict):
            return None
        return data

    def stats(self) -> dict[str, Any]:
        status, data = self._request("GET", "/stats", None, HEALTH_TIMEOUT)
        if status != 200 or not isinstance(data, dict):
            raise LlmError(f"шлюз не отдал сводку (HTTP {status}): {data}")
        return data

    def chat(self, provider: str, prompt: str, max_tokens: int, schema: dict[str, Any] | None,
             json_mode: bool, tag: str = "") -> Completion:
        if provider not in CLOUD_PROVIDERS:
            raise LlmError(f"Неизвестный провайдер облака: {provider}")
        body = {"provider": provider, "prompt": prompt, "max_tokens": max_tokens, "json_schema": schema,
                "json_mode": json_mode, "tag": tag}
        status, data = self._request("POST", "/v1/chat", body, READ_TIMEOUT)
        if status == 403:
            raise GatewayBlocked("шлюз не пропустил данные в облако", list(data.get("reasons") or []))
        if status == 401:
            raise LlmError("шлюз отверг токен сессии: перезапустите gateway.py и клиент")
        if status == 502:
            raise CloudUnavailable(str(data.get("error") or "облако недоступно"))
        if status != 200 or not isinstance(data.get("text"), str):
            raise LlmError(f"шлюз ответил HTTP {status}: {str(data)[:200]}")
        return Completion(
            text=data["text"], prompt_tokens=int(data.get("prompt_tokens") or 0),
            completion_tokens=int(data.get("completion_tokens") or 0),
            seconds=float(data.get("seconds") or 0.0), finish_reason="stop", model=str(data.get("model") or ""),
        )


@dataclass(frozen=True)
class Backend:
    """Модель и параметры запроса. Облако вызывается только через шлюз."""

    provider: str  # "ollama", "gigachat" или "veai"
    model: str = ""
    ollama: OllamaClient | None = None
    gateway: GatewayClient | None = None
    num_ctx: int = 0
    max_tokens: int = 700
    seed: int | None = None
    think: bool | None = None  # None — ключ think в запрос не попадает
    tag: str = ""  # метка причины отправки — в журнал шлюза


@dataclass(frozen=True)
class Completion:
    """Один ответ модели и его цена."""

    text: str
    prompt_tokens: int = 0  # длина всего промпта, включая часть, взятую из кэша префикса
    completion_tokens: int = 0
    seconds: float = 0.0  # весь запрос от отправки до последнего токена
    first_token_seconds: float = 0.0  # от отправки до первого куска текста
    # Время обработки промпта Ollama считает только для части вне кэша префикса, а длину отдаёт всего
    # промпта: делить одно на другое можно лишь там, где кэша не было.
    prompt_seconds: float = 0.0
    generation_seconds: float = 0.0
    load_seconds: float = 0.0  # больше нуля, только если модель грузилась в этом запросе
    finish_reason: str = ""
    model: str = ""

    @property
    def tokens_per_s(self) -> float:
        return self.completion_tokens / self.generation_seconds if self.generation_seconds > 0 else 0.0


def complete(backend: Backend, prompt: str, schema: dict[str, Any] | None) -> Completion:
    """Один запрос: локальная модель или облако через шлюз."""
    if backend.provider != "ollama":
        assert backend.gateway is not None
        return backend.gateway.chat(backend.provider, prompt, backend.max_tokens, schema,
                                    json_mode=schema is not None, tag=backend.tag)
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
        model=backend.model,
    )
