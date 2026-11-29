"""Цепочка MCP-инструментов на GigaChat: search → summarize → saveToFile.

Модель выбирает инструменты и передаёт result_id с шага на шаг. Код следит за
порядком шагов и останавливает цепочку, если шаг вернул ошибку или пустой
результат: следующий инструмент тогда не запускается. Ответ при остановке
строит код по журналу шагов, а не модель, поэтому результата, которого нет,
агент не выдаёт.

Запуск:
  python server.py --verbose                  # окно 1: MCP-сервер цепочки
  python main.py "Найди задачи про отчёт и сохрани сводку в report.json"
  python main.py --list-tools                 # проверка связи без модели
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from gigachat_client import (
    TOKEN_CACHE_FILE,
    GigaChatClient,
    GigaChatError,
    default_ca_cert_files,
)
from mcp_http_client import McpError, McpHttpClient, McpTool

GIGACHAT_CREDENTIALS_ENV = "GIGACHAT_CREDENTIALS"
GIGACHAT_FALLBACK_CREDENTIALS_ENV = "GIGACHAT_API_KEY"
DEFAULT_GIGACHAT_SCOPE = "GIGACHAT_API_PERS"
DEFAULT_MODEL = "GigaChat"
PROJECT_DIR = Path(__file__).resolve().parent
ENV_SEARCH_START = PROJECT_DIR
DEFAULT_LOG_FILE = PROJECT_DIR / "tool_calls.log"
DEFAULT_MCP_URL = "http://127.0.0.1:8765/mcp"
EXIT_COMMAND = "/exit"
TIME_FORMAT = "%Y-%m-%d %H:%M:%S %Z"
# Порядок цепочки задан проектом: каждый шаг получает результат предыдущего.
CHAIN = ("search", "summarize", "saveToFile")
# Запас сверх длины цепочки на повторы после отказа и текст ответа.
MAX_STEPS = 6

SYSTEM_PROMPT = (
    "Ты агент, который выполняет цепочку инструментов: search, затем summarize, "
    "затем saveToFile. Каждый следующий инструмент принимает идентификатор, "
    "который вернул предыдущий, — передавай его как есть, не выдумывай. "
    "Вызывай инструменты по одному. Когда все шаги выполнены, ответь коротко, по-русски."
)

EXAMPLE_QUERIES = (
    "Найди задачи со словом «отчёт», сделай сводку и сохрани её в report.json.",
    "Найди задачи со словом «экспорт», сделай сводку и сохрани в export.json.",
)


class AppError(RuntimeError):
    """Ошибка сценария: неверный ввод, ключ или отказ сервера."""


@dataclass(frozen=True)
class Step:
    """Один вызов инструмента: что просили, что вернулось и чем кончилось.

    status: ok — результат есть; empty — пустой результат; error — ошибка
    инструмента; refused — код не запускал вызов, модель получила отказ.
    """

    number: int
    tool: str
    arguments: dict[str, Any]
    status: str
    text: str


@dataclass(frozen=True)
class ChainRun:
    query: str
    steps: list[Step]
    answer: str
    stop: Step | None
    seconds: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model_calls: int = 0

    @property
    def completed_tools(self) -> list[str]:
        """Инструменты цепочки, которые отработали успешно, по порядку."""
        return [step.tool for step in self.steps if step.status == "ok"]

    @property
    def completed(self) -> bool:
        return self.stop is None and self.completed_tools == list(CHAIN)


def classify(text: str) -> str:
    """Пустой ли результат: search отдаёт флаг empty, остальные при пустоте падают ошибкой."""
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return "ok"
    if isinstance(payload, dict) and payload.get("empty") is True:
        return "empty"
    return "ok"


def run_step(number: int, name: str, arguments: dict[str, Any], done: int,
             connection: McpHttpClient, log_file: Path, query: str) -> Step:
    """Исполняет вызов, если он следующий по порядку цепочки; иначе — отказ без запуска."""
    if name not in CHAIN:
        step = Step(number, name, arguments, "refused",
                    f"Инструмента {name} нет в цепочке. Доступны: {', '.join(CHAIN)}.")
    elif done >= len(CHAIN):
        step = Step(number, name, arguments, "refused", "Цепочка уже завершена.")
    elif name != CHAIN[done]:
        step = Step(number, name, arguments, "refused",
                    f"Сейчас очередь шага {CHAIN[done]}, {name} не выполнен.")
    else:
        try:
            text = connection.call_tool(name, arguments)
        except McpError as exc:
            step = Step(number, name, arguments, "error", str(exc))
        else:
            step = Step(number, name, arguments, classify(text), text)
    log_step(log_file, query, step)
    return step


def log_step(log_file: Path, query: str, step: Step) -> None:
    """Дописывает шаг в журнал: по строке на вызов, включая отказы."""
    line = json.dumps({
        "time": datetime.now().astimezone().strftime(TIME_FORMAT),
        "query": query,
        "step": step.number,
        "tool": step.tool,
        "arguments": step.arguments,
        "status": step.status,
        "text": step.text,
    }, ensure_ascii=False)
    try:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
    except OSError as exc:
        raise AppError(f"Не удалось записать журнал {log_file}: {exc}") from exc


def _function_content(step: Step) -> str:
    """Результат для модели: API разбирает content роли function как JSON."""
    if step.status in ("ok", "empty"):
        return json.dumps({"result": step.text}, ensure_ascii=False)
    return json.dumps({"error": step.text}, ensure_ascii=False)


def _tokens(response: dict[str, Any]) -> tuple[int, int]:
    usage = response.get("usage") or {}
    return int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)


def run_chain(
    query: str,
    client: GigaChatClient,
    model: str,
    connection: McpHttpClient,
    tools: list[McpTool],
    log_file: Path,
    print_request: bool = False,
    on_step: Callable[[Step], None] | None = None,
) -> ChainRun:
    """Цикл агента: модель выбирает шаг, код исполняет или отказывает, остановка — по правилам кода."""
    started = time.time()
    functions = [tool.schema() for tool in tools]
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": query},
    ]
    steps: list[Step] = []
    prompt_tokens = completion_tokens = 0

    for number in range(1, MAX_STEPS + 1):
        body = {"model": model, "messages": messages, "functions": functions,
                "function_call": "auto"}
        if print_request and number == 1:
            print("\nТело запроса к модели (шаг 1):")
            print(json.dumps(body, ensure_ascii=False, indent=2))
        try:
            response = client.chat_messages(None, body)
        except GigaChatError as exc:
            raise AppError(f"GigaChat не ответил: {exc}") from exc
        sent, received = _tokens(response)
        prompt_tokens += sent
        completion_tokens += received

        choices = response.get("choices") or []
        if not choices:
            raise AppError(f"Ответ GigaChat без choices: {response}")
        message = choices[0].get("message") or {}
        call = message.get("function_call")
        if not call:
            return ChainRun(query, steps, (message.get("content") or "").strip(), None,
                            time.time() - started, prompt_tokens, completion_tokens,
                            model_calls=number)

        name = str(call.get("name", ""))
        arguments = call.get("arguments") or {}
        done = len([step for step in steps if step.status == "ok"])
        if isinstance(arguments, dict):
            step = run_step(number, name, arguments, done, connection, log_file, query)
        else:
            step = Step(number, name, {}, "refused", "Аргументы функции — не объект JSON.")
            log_step(log_file, query, step)
        steps.append(step)
        if on_step is not None:
            on_step(step)

        if step.status != "ok":
            # Цепочка останавливается кодом при любом не-ok шаге: следующий инструмент
            # не запускается, модель не получает шанс «додумать» результат.
            return ChainRun(query, steps, "", step, time.time() - started,
                            prompt_tokens, completion_tokens, model_calls=number)

        messages.append({"role": "assistant", "content": "", "function_call": call})
        messages.append({"role": "function", "name": name, "content": _function_content(step)})

    return ChainRun(query, steps, "", None, time.time() - started,
                    prompt_tokens, completion_tokens, model_calls=MAX_STEPS)


def describe_step(step: Step) -> str:
    arguments = json.dumps(step.arguments, ensure_ascii=False) if step.arguments else "—"
    labels = {"ok": "выполнен", "empty": "пустой результат", "error": "ошибка",
              "refused": "не запущен"}
    detail = step.text if step.status in ("error", "refused") else ""
    line = f"шаг {step.number}: {step.tool}({arguments}) → {labels[step.status]}"
    return f"{line}: {detail}" if detail else line


def print_run(run: ChainRun) -> None:
    """Отчёт о шагах строит код по журналу шагов; текст модели показывается только при полной цепочке."""
    print("\nШаги:")
    for step in run.steps:
        print("  " + describe_step(step))
    if not run.steps:
        print("  шагов не было: модель ответила без вызова инструментов")
    if run.stop is not None:
        print(f"Цепочка остановлена на шаге {run.stop.number} ({run.stop.tool}).")
        print("Результат не сформирован: следующие шаги не запускались.")
    elif run.completed:
        print(f"Цепочка завершена: {len(CHAIN)} из {len(CHAIN)} шагов.")
        print(f"\nОтвет: {run.answer}")
    else:
        done = len(run.completed_tools)
        print(f"Цепочка не завершена: выполнено {done} из {len(CHAIN)}.")
        if run.answer:
            print(f"\nОтвет модели (цепочка не завершена): {run.answer}")
    print(f"\nЗапросов к модели: {run.model_calls}, "
          f"токены: {run.prompt_tokens} вход + {run.completion_tokens} выход, "
          f"{run.seconds:.1f} с")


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
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        os.environ.setdefault(key, value.strip().strip("'\""))


@dataclass(frozen=True)
class Options:
    mcp_url: str = DEFAULT_MCP_URL
    model: str = DEFAULT_MODEL
    list_tools: bool = False
    print_request: bool = False
    env_path: Path | None = None
    log_file: Path = DEFAULT_LOG_FILE
    query: str = ""


def parse_args(argv: list[str]) -> Options:
    """Разбор --flag=value и --flag value; неизвестный флаг — ошибка со списком."""
    known = ("--mcp-url", "--model", "--env")
    values: dict[str, str] = {}
    flags: set[str] = set()
    positional: list[str] = []
    args = list(argv)
    while args:
        arg = args.pop(0)
        if arg in ("--list-tools", "--print-request"):
            flags.add(arg)
            continue
        if not arg.startswith("--"):
            positional.append(arg)
            continue
        name, sep, inline = arg.partition("=")
        if name not in known:
            raise AppError(f"Неизвестный аргумент: {arg}. Доступны: "
                           + ", ".join(known + ("--list-tools", "--print-request")))
        if sep:
            values[name] = inline
        elif args:
            values[name] = args.pop(0)
        else:
            raise AppError(f"Аргумент {name} требует значения")
    return Options(
        mcp_url=values.get("--mcp-url", DEFAULT_MCP_URL),
        model=values.get("--model", DEFAULT_MODEL),
        list_tools="--list-tools" in flags,
        print_request="--print-request" in flags,
        env_path=Path(values["--env"]) if "--env" in values else None,
        query=" ".join(positional).strip(),
    )


def connect_mcp(url: str) -> tuple[McpHttpClient, list[McpTool]]:
    client = McpHttpClient(url)
    try:
        client.start()
        tools = client.list_tools()
    except McpError as exc:
        raise AppError(f"MCP-сервер недоступен: {exc}. Запустите: python server.py --verbose") from exc
    if not tools:
        raise AppError("MCP-сервер не вернул ни одного инструмента.")
    return client, tools


def print_tools_table(tools: list[McpTool]) -> None:
    rows = [(tool.name, tool.description) for tool in tools]
    widths = [max(len(header), *(len(row[i]) for row in rows)) for i, header in enumerate(("инструмент", "описание"))]
    template = "  ".join(f"{{:<{w}}}" for w in widths)
    print(template.format("инструмент", "описание"))
    print(template.format("-" * widths[0], "-" * widths[1]))
    for row in rows:
        print(template.format(*row))


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        options = parse_args(sys.argv[1:])
        if options.list_tools:
            client, tools = connect_mcp(options.mcp_url)
            print(f"MCP-адрес: {options.mcp_url}")
            print_tools_table(tools)
            return 0
        load_env_file(options.env_path or find_env_file(ENV_SEARCH_START))
        credentials = os.environ.get(GIGACHAT_CREDENTIALS_ENV) or os.environ.get(
            GIGACHAT_FALLBACK_CREDENTIALS_ENV)
        if not credentials:
            raise AppError(f"В .env не найден ключ {GIGACHAT_CREDENTIALS_ENV}.")
        scope = os.environ.get("GIGACHAT_SCOPE", "").strip() or DEFAULT_GIGACHAT_SCOPE
        gigachat = GigaChatClient(
            credentials=credentials,
            scope=scope,
            ca_cert_files=default_ca_cert_files(),
            token_cache_file=TOKEN_CACHE_FILE,
        )
        mcp, tools = connect_mcp(options.mcp_url)
    except AppError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    except GigaChatError as exc:
        print(f"Ошибка авторизации: {exc}", file=sys.stderr)
        return 1

    queries = [options.query] if options.query else None
    try:
        while True:
            if queries is None:
                query = input("\nЗапрос (или /exit): ").strip()
                if query.lower() == EXIT_COMMAND or not query:
                    return 0
            else:
                query = queries.pop(0)
            run = run_chain(query, gigachat, options.model, mcp, tools,
                            options.log_file, options.print_request)
            print_run(run)
            if queries is not None and not queries:
                return 0 if run.completed else 1
    except AppError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        print()
        return 0


if __name__ == "__main__":
    sys.exit(main())
