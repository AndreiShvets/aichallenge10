"""Агент с тремя MCP-серверами: трекер, цепочка сводки и файловая система.

Агент поднимает все серверы через реестр, отдаёт модели один список инструментов
с префиксами серверов и маршрутизирует каждый вызов по имени. Если сервер
недоступен, вызов к нему не уходит, модели возвращается текст об ошибке, и
итог строится по журналу вызовов, а не по тексту модели.

Запуск (три окна или фон):
  python tracker_server.py --port 8799        # трекер (можно не запускать — проверка отказа)
  python chain_server.py --port 8765          # цепочка search → summarize
  python main.py "Найди задачи со словом «отчёт», сделай сводку и запиши её в файл report.json"
  python main.py --list-tools                  # только список инструментов, без модели
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from gigachat_client import (
    TOKEN_CACHE_FILE,
    GigaChatClient,
    GigaChatError,
    default_ca_cert_files,
)
from mcp_http_client import McpError
from registry import NAME_SEPARATOR, Registry, build_registry, chain_spec, filesystem_spec, tracker_spec

GIGACHAT_CREDENTIALS_ENV = "GIGACHAT_CREDENTIALS"
DEFAULT_GIGACHAT_SCOPE = "GIGACHAT_API_PERS"
DEFAULT_MODEL = "GigaChat"
PROJECT_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = PROJECT_DIR / "workspace"
DEFAULT_LOG_FILE = PROJECT_DIR / "tool_calls.log"
DEFAULT_TRACKER_URL = "http://127.0.0.1:8799/mcp"
DEFAULT_CHAIN_URL = "http://127.0.0.1:8765/mcp"
# Длинный флоу: поиск в трекере, сводка, запись файла — больше шагов не нужно.
MAX_STEPS = 8

SYSTEM_PROMPT = (
    "Ты агент с инструментами трёх MCP-серверов. Имена инструментов содержат "
    "префикс сервера через «__»: tracker__ — трекер задач, chain__ — поиск и сводка, "
    "filesystem__ — файлы. "
    "Выполняй шаги по порядку, каждый следующий принимает результат предыдущего. "
    "Сначала всегда ищи задачи через chain__search: идентификаторы результатов "
    "создают только инструменты, выдуманный result_id сервер не узнает. "
    "Чтобы записать сводку в файл, вызови filesystem__write_file: в path укажи только "
    "имя файла, в content передай текст из поля text результата summarize. "
    "Папки не проверяй и не создавай — пиши файл сразу. "
    "Инструмент вызывается функцией, а не текстом: не пиши имя инструмента и аргументы в ответе. "
    "Если инструмент вернул ошибку или сервер недоступен, не придумывай результат: "
    "скажи, что именно не получилось. Ответ — коротко, по-русски."
)

EXAMPLE_QUERY = (
    "Найди задачи со словом «отчёт», сделай сводку и запиши её в файл report.json."
)


class AppError(RuntimeError):
    """Ошибка сценария: неверный ввод, ключ или отказ всех серверов."""


@dataclass(frozen=True)
class CallRecord:
    """Один вызов инструмента: что вызвано, куда ушло и чем кончилось."""

    number: int
    name: str
    server: str
    arguments: dict[str, Any]
    status: str  # ok — результат; error — ошибка сервера или инструмента; unavailable — сервер недоступен
    text: str


@dataclass(frozen=True)
class AgentRun:
    query: str
    calls: list[CallRecord]
    answer: str
    model_calls: int
    prompt_tokens: int
    completion_tokens: int
    seconds: float


def server_of(public_name: str) -> str:
    """Сервер инструмента по префиксу; без префикса — пустая строка."""
    head, sep, _ = public_name.partition(NAME_SEPARATOR)
    return head if sep else ""


def call_tool(registry: Registry, number: int, name: str, arguments: dict[str, Any],
              log_file: Path, query: str) -> CallRecord:
    """Выполняет вызов через реестр и пишет его в журнал, включая отказы."""
    server = server_of(name)
    try:
        route = registry.route(name)
    except McpError as exc:
        record = CallRecord(number, name, server, arguments, "error", str(exc))
    else:
        if route.server in registry.unavailable:
            record = CallRecord(number, name, route.server, arguments, "unavailable",
                                f"сервер {route.server} недоступен: {registry.unavailable[route.server]}")
        else:
            try:
                text = registry.call(name, arguments)
            except McpError as exc:
                status = "unavailable" if "недоступен" in str(exc) else "error"
                record = CallRecord(number, name, route.server, arguments, status, str(exc))
            else:
                record = CallRecord(number, name, route.server, arguments, "ok", text)
    log_call(log_file, query, record)
    return record


def log_call(log_file: Path, query: str, record: CallRecord) -> None:
    line = json.dumps({
        "time": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
        "query": query,
        "step": record.number,
        "tool": record.name,
        "server": record.server,
        "arguments": record.arguments,
        "status": record.status,
        "text": record.text,
    }, ensure_ascii=False)
    try:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
    except OSError as exc:
        raise AppError(f"Не удалось записать журнал {log_file}: {exc}") from exc


def _function_content(record: CallRecord) -> str:
    """Результат для модели: ok — текст, иначе — ошибка, которую модель должна увидеть."""
    key = "result" if record.status == "ok" else "error"
    return json.dumps({key: record.text}, ensure_ascii=False)


def _tokens(response: dict[str, Any]) -> tuple[int, int]:
    usage = response.get("usage") or {}
    return int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)


def run_agent(query: str, client: GigaChatClient, model: str, registry: Registry,
              log_file: Path, print_request: bool = False) -> AgentRun:
    """Цикл агента: модель выбирает инструмент, код маршрутизирует вызов и возвращает результат."""
    started = time.time()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": query},
    ]
    calls: list[CallRecord] = []
    prompt_tokens = completion_tokens = 0
    model_calls = 0

    for _ in range(MAX_STEPS):
        body = {"model": model, "messages": messages,
                "functions": registry.schemas(), "function_call": "auto"}
        if print_request and model_calls == 0:
            print("\nТело запроса к модели (первый запрос):")
            print(json.dumps(body, ensure_ascii=False, indent=2))
        try:
            response = client.chat_messages(None, body)
        except GigaChatError as exc:
            raise AppError(f"GigaChat не ответил: {exc}") from exc
        model_calls += 1
        sent, received = _tokens(response)
        prompt_tokens += sent
        completion_tokens += received

        choices = response.get("choices") or []
        if not choices:
            raise AppError(f"Ответ GigaChat без choices: {response}")
        message = choices[0].get("message") or {}
        call = message.get("function_call")
        if not call:
            return AgentRun(query, calls, (message.get("content") or "").strip(), model_calls,
                            prompt_tokens, completion_tokens, time.time() - started)

        name = str(call.get("name", ""))
        arguments = call.get("arguments") or {}
        if not isinstance(arguments, dict):
            arguments = {}
        record = call_tool(registry, len(calls) + 1, name, arguments, log_file, query)
        calls.append(record)
        messages.append({"role": "assistant", "content": "", "function_call": call})
        messages.append({"role": "function", "name": name, "content": _function_content(record)})

    return AgentRun(query, calls, "", model_calls, prompt_tokens, completion_tokens,
                    time.time() - started)


def describe_call(record: CallRecord) -> str:
    arguments = json.dumps(record.arguments, ensure_ascii=False) if record.arguments else "—"
    labels = {"ok": "выполнен", "error": "ошибка", "unavailable": "сервер недоступен"}
    line = f"шаг {record.number}: {record.name}({arguments}) → {labels[record.status]}"
    return f"{line}: {record.text}" if record.status != "ok" else line


def unavailable_notice(registry: Registry) -> str:
    """Итог строит код, а не модель: модель может не назвать недоступный сервер сама."""
    if not registry.unavailable:
        return ""
    labels = ", ".join(sorted(registry.unavailable))
    return (f"Внимание: сервер недоступен ({labels}). Данные с него в итог не входят, "
            "поэтому ответ может быть неполным.")


def print_run(run: AgentRun, registry: Registry) -> None:
    """Отчёт строит код по журналу вызовов; текст модели выводится как ответ, но не как факт."""
    print("\nВызовы:")
    if not run.calls:
        print("  вызовов не было: модель ответила без инструментов")
    for record in run.calls:
        print("  " + describe_call(record))
    if registry.unavailable:
        print("\nНедоступны:")
        for label, reason in registry.unavailable.items():
            print(f"  {label}: {reason}")
    if run.answer:
        print(f"\nОтвет модели: {run.answer}")
    notice = unavailable_notice(registry)
    if notice:
        print(f"\n{notice}")
    print(f"\nЗапросов к модели: {run.model_calls}, токены: {run.prompt_tokens} вход + "
          f"{run.completion_tokens} выход, {run.seconds:.1f} с")


def find_env_file(start: Path) -> Path:
    for directory in (start, *start.parents):
        candidate = directory / ".env"
        if candidate.is_file():
            return candidate
    raise AppError(f"Файл .env не найден ни в {start}, ни в его родительских папках.")


def load_env_file(path: Path) -> None:
    """Читает .env в os.environ, не перетирая уже заданные переменные."""
    if not path.is_file():
        raise AppError(f"Файл с ключом не найден: {path}")
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def build_default_registry(tracker_url: str, chain_url: str) -> Registry:
    return build_registry([
        filesystem_spec(WORKSPACE_DIR),
        tracker_spec(tracker_url),
        chain_spec(chain_url),
    ])


def print_tools(registry: Registry) -> None:
    for label in ("filesystem", "tracker", "chain"):
        if label in registry.unavailable:
            print(f"{label}: недоступен ({registry.unavailable[label]})")
        else:
            names = registry.tools_by_server.get(label, [])
            print(f"{label}: {len(names)} инструментов — {', '.join(names)}")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = list(sys.argv[1:] if argv is None else argv)
    list_only = "--list-tools" in args
    print_request = "--print-request" in args
    args = [arg for arg in args if arg not in ("--list-tools", "--print-request")]
    query = " ".join(args).strip()

    registry = build_default_registry(DEFAULT_TRACKER_URL, DEFAULT_CHAIN_URL)
    try:
        if list_only:
            print_tools(registry)
            return 0
        if not registry.tools:
            raise AppError("Ни один MCP-сервер не ответил: агент работать не может.")
        load_env_file(find_env_file(PROJECT_DIR))
        credentials = os.environ.get(GIGACHAT_CREDENTIALS_ENV)
        if not credentials:
            raise AppError(f"В .env не найден ключ {GIGACHAT_CREDENTIALS_ENV}.")
        client = GigaChatClient(
            credentials=credentials,
            scope=os.environ.get("GIGACHAT_SCOPE", "").strip() or DEFAULT_GIGACHAT_SCOPE,
            ca_cert_files=default_ca_cert_files(),
            token_cache_file=TOKEN_CACHE_FILE,
        )
        if not query:
            query = EXAMPLE_QUERY
        print_tools(registry)
        model = os.environ.get("GIGACHAT_MODEL", "").strip() or DEFAULT_MODEL
        run = run_agent(query, client, model, registry, DEFAULT_LOG_FILE, print_request)
        print_run(run, registry)
        return 0 if run.answer else 1
    except (AppError, GigaChatError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    finally:
        registry.close()


if __name__ == "__main__":
    sys.exit(main())
