"""HTTP-API сервиса на стандартной библиотеке: маршруты, JSON, ошибки и журнал запросов.

Маршруты и формы ответов описаны в openapi/openapi.yaml; здесь они лишь исполняются.
Текст вопроса в журнал не попадает — только путь, статус и время: вопрос может содержать что угодно.
"""

from __future__ import annotations

import json
import re
import signal
import sys
import threading
import time
import traceback
import urllib.parse
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

from agent import Agent, AgentError
from assistant import Assistant
from cache import AnswerCache, cache_key
from config import Settings
from gigachat_client import GigaChatError
from limits import Limiter
from llm import LlmError
from metrics import METRICS
from notes import NoteStore
from ollama_client import OllamaError
from resilience import BusyError

# Те же границы, что в контракте; здесь они проверяются ещё раз, чтобы контракт и код не разошлись.
MIN_QUESTION = 3
MAX_QUESTION = 1000
MAX_BODY_BYTES = 16 * 1024
UNAVAILABLE_MESSAGE = "Не ответила ни локальная модель, ни облако. Попробуйте позже."
AGENT_UNAVAILABLE_MESSAGE = "Помощник не ответил: облачная модель не ответила. Попробуйте позже."
# Идентификатор устройства: клиент генерирует его сам (UUID или случайная строка), сервер не проверяет его подлинность.
CLIENT_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


class ApiError(Exception):
    """Ответ с кодом ошибки: 400 для неверного запроса, 404 для неизвестного пути."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass(frozen=True)
class Route:
    """Что нужно обработчику запросов: конвейер, агент, заметки, файл спецификации, режим журнала."""

    assistant: Assistant
    agent: Agent
    notes: NoteStore
    openapi_file: Path
    quiet: bool = False
    cache: AnswerCache | None = None
    limiter: Limiter | None = None
    # Карта курса (w7t5): готовый JSON от build_map.py, без вызовов моделей.
    map_file: Path | None = None


def make_handler(route: Route) -> type[BaseHTTPRequestHandler]:
    # Метки пути для метрик: неизвестные пути схлопываются в other, чтобы число серий не росло от сканеров.
    known_paths = {"/api/health", "/api/tools", "/api/notes", "/api/openapi.yaml", "/api/course-map",
                   "/api/ask", "/api/chat", "/api/chat/confirm"}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "CourseAssistant"
        status_sent = 0

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 — сигнатура базового класса
            """Стандартный журнал доступа заменён своим, без строки запроса."""

        def _mark(self) -> None:
            """Начало запроса: путь становится меткой обращений к моделям в этом потоке."""
            self._started = time.monotonic()
            self._recorded = False
            METRICS.current_path = self.path.split("?", 1)[0]

        def _record(self, status: int) -> None:
            if self._recorded:
                return
            self._recorded = True
            path = self.path.split("?", 1)[0]
            if path != "/metrics":
                METRICS.http(path if path in known_paths else "other", self.command or "", status, time.monotonic() - self._started)

        def do_GET(self) -> None:
            started = time.monotonic()
            self._mark()
            try:
                if self.path == "/metrics":
                    # Только для Prometheus во внутренней сети: Caddy сюда не проксирует.
                    self._send(200, METRICS.render().encode("utf-8"), "text/plain; version=0.0.4; charset=utf-8")
                elif self.path == "/api/health":
                    self._json(200, route.assistant.health())
                elif self.path == "/api/tools":
                    self._json(200, {"tools": route.agent.registry.describe()})
                elif self.path.split("?", 1)[0] == "/api/notes":
                    tag = self._query().get("tag", [None])[0]
                    notes = route.notes.list(self._client_id(), tag)
                    self._json(200, {"notes": notes, "total": len(notes)})
                elif self.path == "/api/openapi.yaml":
                    self._send(200, route.openapi_file.read_bytes(), "application/yaml; charset=utf-8")
                elif self.path == "/api/course-map":
                    if route.map_file is None or not route.map_file.is_file():
                        raise ApiError(404, "Карта курса не собрана: запустите w7t5/build_map.py")
                    self._send(200, route.map_file.read_bytes(), "application/json; charset=utf-8")
                else:
                    raise ApiError(404, "Нет такого ресурса")
            except ApiError as exc:
                self._json(exc.status, {"error": exc.message})
            except OSError:
                # Спецификация не читается: сервис без контракта отвечать не должен.
                self._internal(RuntimeError("не читается файл спецификации"))
            except Exception as exc:  # noqa: BLE001 — любая ошибка должна стать ответом 500, а не обрывом связи
                self._internal(exc)
            self._log("GET", started)

        def do_POST(self) -> None:
            started = time.monotonic()
            self._mark()
            answered_by = ""
            try:
                if self.path == "/api/ask":
                    question = self._question()
                    self._check_limits(device=False)
                    key = cache_key("ask", question)
                    hit = route.cache.get(key) if route.cache is not None else None
                    METRICS.cache("ask", hit is not None)
                    if hit is not None:
                        answered_by = "cache"
                        self._json(200, hit, {"X-Cache": "hit"})
                    else:
                        answer = route.assistant.ask(question)
                        answered_by = answer.answered_by
                        payload = answer.to_dict()
                        if route.cache is not None and answer.found:
                            route.cache.put(key, payload)
                        self._json(200, payload, {"X-Cache": "miss"})
                elif self.path == "/api/chat":
                    self._check_limits(device=True)
                    payload = self._body()
                    message = payload.get("message")
                    if not isinstance(message, str):
                        raise ApiError(400, "В JSON должно быть поле message со строкой")
                    message = message.strip()
                    if not MIN_QUESTION <= len(message) <= MAX_QUESTION:
                        raise ApiError(400, f"Сообщение должно быть от {MIN_QUESTION} до {MAX_QUESTION} символов")
                    conversation = payload.get("conversation_id")
                    if conversation is not None and not isinstance(conversation, str):
                        raise ApiError(400, "conversation_id должен быть строкой")
                    result = route.agent.chat(self._client_id(), message, conversation)
                    answered_by = f"agent:{result['answered_by']}:{result['status']}"
                    self._json(200, result, {"X-Cache": "hit" if result["answered_by"] == "cache" else "miss"})
                elif self.path == "/api/chat/confirm":
                    self._check_limits(device=True)
                    payload = self._body()
                    conversation = payload.get("conversation_id")
                    pending = payload.get("pending_id")
                    accept = payload.get("accept")
                    if not isinstance(conversation, str) or not isinstance(pending, str) or not isinstance(accept, bool):
                        raise ApiError(400, "Нужны conversation_id и pending_id (строки) и accept (true или false)")
                    result = route.agent.confirm(self._client_id(), conversation, pending, accept)
                    answered_by = f"agent:{result['status']}"
                    self._json(200, result)
                else:
                    self._drain()
                    raise ApiError(404, "Нет такого ресурса")
            except ApiError as exc:
                self._json(exc.status, {"error": exc.message})
            except AgentError as exc:
                self._json(404, {"error": str(exc)})
            except BusyError:
                METRICS.rejected("busy")
                self._json(503, {"error": "Сервер занят: слишком много одновременных запросов. Повторите через несколько секунд."})
            except LlmError as exc:
                print(f"ошибка модели: {exc}", file=sys.stderr, flush=True)
                message = AGENT_UNAVAILABLE_MESSAGE if self.path.startswith("/api/chat") else UNAVAILABLE_MESSAGE
                self._json(503, {"error": message})
            except (OllamaError, GigaChatError) as exc:
                print(f"ошибка модели: {exc}", file=sys.stderr, flush=True)
                self._json(503, {"error": UNAVAILABLE_MESSAGE})
            except Exception as exc:  # noqa: BLE001
                self._internal(exc)
            self._log("POST", started, answered_by)

        def _check_limits(self, device: bool) -> None:
            """Лимиты проверяются до вызова модели: исчерпанный лимит не стоит ни токена."""
            if route.limiter is None:
                return
            budget = route.limiter.budget_message()
            if budget is not None:
                METRICS.rejected("budget")
                raise ApiError(429, budget)
            if device:
                wait = route.limiter.device_wait(self._client_id())
                if wait > 0:
                    METRICS.rejected("device")
                    raise ApiError(429, f"Лимит {route.limiter.per_hour} запросов в час для устройства исчерпан. "
                                        f"Повторите через {max(1, round(wait / 60))} мин.")

        def _question(self) -> str:
            """Вопрос из JSON-тела, уже проверенный по границам контракта."""
            payload = self._body()
            if not isinstance(payload.get("question"), str):
                raise ApiError(400, "В JSON должно быть поле question со строкой")
            question = payload["question"].strip()
            if len(question) < MIN_QUESTION:
                raise ApiError(400, f"Вопрос короче {MIN_QUESTION} символов")
            if len(question) > MAX_QUESTION:
                raise ApiError(400, f"Вопрос длиннее {MAX_QUESTION} символов")
            return question

        def _body(self) -> dict[str, Any]:
            """JSON-объект из тела, не больше лимита; всё остальное — 400."""
            raw = self.headers.get("Content-Length")
            if raw is None or not raw.isascii() or not raw.isdecimal():
                self.close_connection = True
                raise ApiError(400, "Нужен Content-Length и JSON-тело")
            size = int(raw)
            if size > MAX_BODY_BYTES:
                self.close_connection = True
                raise ApiError(400, f"Тело запроса больше {MAX_BODY_BYTES} байт")
            body = self.rfile.read(size)
            try:
                payload = json.loads(body.decode("utf-8"))
            except (ValueError, UnicodeDecodeError) as exc:
                raise ApiError(400, "Тело запроса не является JSON") from exc
            if not isinstance(payload, dict):
                raise ApiError(400, "Тело запроса должно быть JSON-объектом")
            return payload

        def _client_id(self) -> str:
            """Идентификатор устройства из заголовка X-Client-Id: без него заметки и диалоги недоступны."""
            value = self.headers.get("X-Client-Id", "").strip()
            if not CLIENT_ID.match(value):
                raise ApiError(400, "Нужен заголовок X-Client-Id: 8–64 символа (буквы, цифры, -, _) — идентификатор устройства")
            return value

        def _query(self) -> dict[str, list[str]]:
            return parse_qs(urllib.parse.urlsplit(self.path).query)

        def _drain(self) -> None:
            """Дочитать тело, чтобы соединение можно было использовать дальше."""
            raw = self.headers.get("Content-Length")
            if raw and raw.isascii() and raw.isdecimal() and int(raw) <= MAX_BODY_BYTES:
                self.rfile.read(int(raw))
            else:
                self.close_connection = True

        def _json(self, status: int, payload: dict[str, Any], headers: dict[str, str] | None = None) -> None:
            self._send(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8", headers)

        def _send(self, status: int, body: bytes, content_type: str, headers: dict[str, str] | None = None) -> None:
            self._record(status)
            self.status_sent = status
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            try:
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass  # клиент ушёл до ответа: запрос уже записан в журнал, трейсбек не нужен

        def _internal(self, exc: BaseException) -> None:
            traceback.print_exc(file=sys.stderr)
            sys.stderr.flush()
            self._json(500, {"error": "Внутренняя ошибка сервиса"})

        def _log(self, method: str, started: float, answered_by: str = "") -> None:
            if route.quiet:
                return
            record = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "method": method,
                      "path": self.path.split("?")[0], "status": self.status_sent,
                      "ms": int((time.monotonic() - started) * 1000)}
            if answered_by:
                record["answered_by"] = answered_by
            print(json.dumps(record, ensure_ascii=False), flush=True)

    return Handler


def serve(settings: Settings, assistant: Assistant, agent: Agent, quiet: bool = False,
          cache: AnswerCache | None = None, limiter: Limiter | None = None) -> int:
    """Поднимает сервер и обслуживает запросы до SIGTERM или SIGINT."""
    server = ThreadingHTTPServer((settings.host, settings.port),
                                 make_handler(Route(assistant, agent, agent.notes, settings.openapi_file, quiet, cache, limiter,
                                                    settings.map_file)))
    server.daemon_threads = True
    print(f"Ассистент по курсу слушает {settings.host}:{settings.port}. Фрагментов в индексе: "
          f"{len(assistant.chunks)}, инструментов агента: {len(agent.registry.describe())}.", flush=True)

    def terminate(signum: int, frame: Any) -> None:  # noqa: ARG001 — сигнатура обработчика сигнала
        # shutdown() блокирует до выхода цикла, поэтому её нельзя вызывать в самом обработчике сигнала.
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        server.server_close()
    return 0
