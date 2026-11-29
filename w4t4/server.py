"""MCP-сервер цепочки: search → summarize → saveToFile поверх mock-трекера.

Данные между шагами передаются по ссылке: search сохраняет результат у себя и
возвращает result_id, summarize по нему возвращает summary_id, saveToFile
записывает сводку в песочницу. Модель ссылки не переписывает и данных не
переносит, поэтому корректность передачи проверяется по самим значениям.

Пустой или неверный вход — ошибка инструмента (isError), а не падение сервера.
Сбой и пустой результат для демонстрации задаются флагами запуска.

Запуск: python server.py [--host 127.0.0.1] [--port 8765] [--sandbox PATH]
                         [--fail NAME] [--empty search] [--verbose]
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from tracker import STATUSES, Task, Tracker, TrackerError

PROTOCOL_VERSION = "2025-03-26"
SERVER_INFO = {"name": "chain-server", "version": "0.1.0"}
MCP_PATH = "/mcp"
MAX_BODY_BYTES = 1_000_000
PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_SANDBOX = PROJECT_DIR / "sandbox"

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602


class ToolError(ValueError):
    """Ошибка предметной области: показывается модели текстом с isError."""


class ResultStore:
    """Результаты шагов по ссылкам. Живут в памяти процесса сервера."""

    def __init__(self) -> None:
        self._items: dict[str, tuple[str, dict[str, Any]]] = {}

    def put(self, kind: str, payload: dict[str, Any]) -> str:
        result_id = f"{kind}-{len(self._items) + 1}"
        self._items[result_id] = (kind, payload)
        return result_id

    def get(self, result_id: str, kind: str) -> dict[str, Any]:
        item = self._items.get(result_id)
        if item is None:
            raise ToolError(f"Результат {result_id} не найден: сначала выполните предыдущий шаг")
        stored_kind, payload = item
        if stored_kind != kind:
            raise ToolError(f"{result_id} — это результат {stored_kind}, а нужен {kind}")
        return payload


@dataclass
class Services:
    tracker: Tracker
    results: ResultStore = field(default_factory=ResultStore)
    sandbox: Path = DEFAULT_SANDBOX
    # Демонстрация сбоев: инструмент с этим именем всегда возвращает ошибку.
    fail: str | None = None
    # Демонстрация пустого результата: search не находит ничего.
    empty_search: bool = False


def _dump(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _required_str(arguments: dict[str, Any], name: str) -> str:
    value = arguments.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ToolError(f"Параметр {name} обязателен и не может быть пустым")
    return value.strip()


def task_view(task: Task) -> dict[str, str]:
    return {
        "key": task.key,
        "summary": task.summary,
        "status": task.status,
        "assignee": task.assignee,
        "priority": task.priority,
    }


def search_tool(services: Services, arguments: dict[str, Any]) -> str:
    query = _required_str(arguments, "query")
    tasks = [] if services.empty_search else services.tracker.search(query)
    payload = {
        "query": query,
        "count": len(tasks),
        "empty": not tasks,
        "tasks": [task_view(task) for task in tasks],
    }
    result_id = services.results.put("search", payload)
    return _dump({"result_id": result_id, **payload})


def summarize_tool(services: Services, arguments: dict[str, Any]) -> str:
    source_id = _required_str(arguments, "result_id")
    found = services.results.get(source_id, "search")
    tasks = found["tasks"]
    if not tasks:
        raise ToolError(f"Нечего сводить: в {source_id} нет задач")
    by_status = Counter(task["status"] for task in tasks)
    by_assignee = Counter(task["assignee"] or "не назначен" for task in tasks)
    keys = [task["key"] for task in tasks]
    text = (
        f"Найдено задач по запросу «{found['query']}»: {len(tasks)} ({', '.join(keys)}). "
        + "Статусы: " + ", ".join(f"{status} {by_status[status]}" for status in STATUSES if by_status[status])
        + ". Исполнители: " + ", ".join(f"{name} {count}" for name, count in sorted(by_assignee.items()))
        + "."
    )
    payload = {
        "source": source_id,
        "count": len(tasks),
        "keys": keys,
        "by_status": {status: by_status[status] for status in STATUSES if by_status[status]},
        "by_assignee": dict(sorted(by_assignee.items())),
        "text": text,
    }
    summary_id = services.results.put("summary", payload)
    return _dump({"summary_id": summary_id, **payload})


def save_to_file_tool(services: Services, arguments: dict[str, Any]) -> str:
    summary = services.results.get(_required_str(arguments, "summary_id"), "summary")
    name = _required_str(arguments, "name")
    if Path(name).name != name or name in (".", ".."):
        raise ToolError("Имя файла не должно содержать папок: укажите только имя")
    services.sandbox.mkdir(parents=True, exist_ok=True)
    body = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    (services.sandbox / name).write_text(body, encoding="utf-8")
    return _dump({"file": name, "bytes": len(body.encode("utf-8"))})


# Описания уходят клиенту в tools/list: по ним модель решает, что вызвать.
TOOLS: tuple[dict[str, Any], ...] = (
    {
        "name": "search",
        "description": "Ищет задачи трекера по слову или фразе в названии. Возвращает "
                       "result_id: его передают следующему шагу, а не текст результата.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Слово или фраза из названия задачи."},
            },
            "required": ["query"],
        },
        "handler": search_tool,
    },
    {
        "name": "summarize",
        "description": "Строит сводку по результату search: число задач, статусы, исполнители. "
                       "Принимает result_id из search и возвращает summary_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "result_id": {"type": "string", "description": "result_id из результата search."},
            },
            "required": ["result_id"],
        },
        "handler": summarize_tool,
    },
    {
        "name": "saveToFile",
        "description": "Сохраняет сводку в файл песочницы. Принимает summary_id из summarize "
                       "и имя файла без папок.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "summary_id": {"type": "string", "description": "summary_id из результата summarize."},
                "name": {"type": "string", "description": "Имя файла, например report.json."},
            },
            "required": ["summary_id", "name"],
        },
        "handler": save_to_file_tool,
    },
)
TOOLS_BY_NAME = {tool["name"]: tool for tool in TOOLS}


def rpc_result(request_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def rpc_error(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def call_tool(services: Services, params: dict[str, Any]) -> dict[str, Any]:
    tool = TOOLS_BY_NAME[params["name"]]
    arguments = params.get("arguments") or {}
    try:
        if services.fail == tool["name"]:
            raise ToolError(f"Сбой инструмента {tool['name']}: сервер запущен с --fail")
        text = tool["handler"](services, arguments)
    except (ToolError, TrackerError) as exc:
        return {"content": [{"type": "text", "text": str(exc)}], "isError": True}
    return {"content": [{"type": "text", "text": text}], "isError": False}


def handle_message(services: Services, message: Any) -> dict[str, Any] | None:
    """Ответ на одно JSON-RPC сообщение; None — уведомление, ответа не требует."""
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
        return rpc_error(None, INVALID_REQUEST, "Ожидается объект JSON-RPC 2.0")
    method = message.get("method")
    if "id" not in message:
        return None
    request_id = message["id"]
    if not isinstance(method, str):
        return rpc_error(request_id, INVALID_REQUEST, "Отсутствует метод")
    params = message.get("params") or {}
    if method == "initialize":
        return rpc_result(request_id, {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {}},
            "serverInfo": SERVER_INFO,
        })
    if method == "tools/list":
        public = [{key: value for key, value in tool.items() if key != "handler"}
                  for tool in TOOLS]
        return rpc_result(request_id, {"tools": public})
    if method == "tools/call":
        if not isinstance(params, dict) or not isinstance(params.get("name"), str):
            return rpc_error(request_id, INVALID_PARAMS, "Нужен параметр name")
        if params["name"] not in TOOLS_BY_NAME:
            return rpc_error(request_id, INVALID_PARAMS,
                             f"Инструмент {params['name']} не найден")
        return rpc_result(request_id, call_tool(services, params))
    return rpc_error(request_id, METHOD_NOT_FOUND, f"Метод {method} не поддерживается")


def _show(direction: str, text: str) -> None:
    stamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{stamp}] {direction}\n{text}", flush=True)


def make_handler(services: Services, verbose: bool = False) -> type[BaseHTTPRequestHandler]:
    class McpHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 — имя задано http.server
            if self.path != MCP_PATH:
                self._send_json(404, rpc_error(None, INVALID_REQUEST, "Нет такого пути"))
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if length < 0 or length > MAX_BODY_BYTES:
                self._send_json(413, rpc_error(None, INVALID_REQUEST, "Тело запроса неверной длины"))
                return
            raw = self.rfile.read(length)
            if verbose:
                _show("← запрос", raw.decode("utf-8", errors="replace"))
            try:
                message = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(400, rpc_error(None, PARSE_ERROR, "Тело не является JSON"))
                return
            response = handle_message(services, message)
            if response is None:
                if verbose:
                    _show("→ ответ HTTP 202", "(уведомление, тела нет)")
                self.send_response(202)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self._send_json(200, response)

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            if verbose:
                _show(f"→ ответ HTTP {status}", body.decode("utf-8"))
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            # Журнал HTTP-запросов не нужен: вызовы видны в ответах клиента.
            return

    return McpHandler


def serve(host: str, port: int, services: Services | None = None,
          verbose: bool = False) -> ThreadingHTTPServer:
    """Создаёт сервер, но не запускает его: вызывающий решает, когда крутить цикл."""
    services = services or Services(Tracker())
    return ThreadingHTTPServer((host, port), make_handler(services, verbose))


def main(argv: list[str]) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    host, port, verbose = "127.0.0.1", 8765, False
    sandbox, fail, empty = DEFAULT_SANDBOX, None, None
    args = list(argv)
    while args:
        arg = args.pop(0)
        if arg == "--verbose":
            verbose = True
            continue
        if arg not in ("--host", "--port", "--sandbox", "--fail", "--empty") or not args:
            print(f"Неизвестный аргумент: {arg}. Доступны: --host, --port, --sandbox, "
                  "--fail NAME, --empty search, --verbose", file=sys.stderr)
            return 1
        value = args.pop(0)
        if arg == "--host":
            host = value
        elif arg == "--port":
            port = int(value)
        elif arg == "--sandbox":
            sandbox = Path(value)
        elif arg == "--fail":
            if value not in TOOLS_BY_NAME:
                print(f"--fail: неизвестный инструмент {value}. Доступны: "
                      + ", ".join(TOOLS_BY_NAME), file=sys.stderr)
                return 1
            fail = value
        else:
            if value != "search":
                print("--empty: пустой результат задаётся только для search", file=sys.stderr)
                return 1
            empty = value
    services = Services(Tracker(), sandbox=sandbox, fail=fail, empty_search=empty == "search")
    httpd = serve(host, port, services, verbose=verbose)
    print(f"MCP-сервер цепочки слушает http://{host}:{httpd.server_address[1]}{MCP_PATH}")
    if fail:
        print(f"Включён сбой: инструмент {fail} возвращает ошибку.")
    if empty:
        print("Включён пустой результат: search ничего не находит.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
