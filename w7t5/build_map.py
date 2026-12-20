"""Сборка карты курса для сервиса «Ассистент по курсу»: задания → что от чего зависит.

Читает README каждого задания и просит модель извлечь короткое описание и список заданий,
на которые оно опирается. Результат — w7t5/course_map.json, его отдаёт GET /api/course-map.

    python3 w7t5/build_map.py                 # GigaChat по умолчанию
    python3 w7t5/build_map.py --parallel=2    # осторожнее к лимиту параллельных запросов
    python3 w7t5/build_map.py --chars=4000    # сколько символов README отдавать модели
    python3 w7t5/build_map.py --only=w4t5,w5t1   # переспросить модель только про эти задания

Ключ GigaChat берётся из .env выше по дереву (как в остальных задачах), содержимое .env не печатается.
Ошибка одного задания не роняет сборку: узел получается по заголовку README, связи — по упоминаниям кодов.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
OUT_FILE = HERE / "course_map.json"
TASK_DIR = re.compile(r"^w([1-7])t([1-5])$")
MODEL = "GigaChat"
# Задание без README: строка из таблицы корневого README.
FALLBACK = {
    "w1t1": ("Авторизация, список моделей и баланс",
             "Авторизация в GigaChat API, список моделей и остаток токенов пакета.",
             ["GigaChat API", "OAuth"]),
}
TITLE_FROM_HEADING = re.compile(r"^#\s*w\d+t\d+\s*[—-]\s*(.+)$", re.M)

sys.path.insert(0, str(REPO_ROOT / "w1t5"))
from gigachat_client import (  # noqa: E402
    CA_CERT_FILES, CERT_DIR, DEFAULT_SCOPE, TOKEN_CACHE_FILE, GigaChatClient, GigaChatError,
)


class AppError(RuntimeError):
    """Ошибка сценария сборки карты."""


@dataclass
class Task:
    """Одно задание и то, что про него сказала модель."""

    id: str
    week: int
    number: int
    title: str = ""
    summary: str = ""
    topics: list[str] = field(default_factory=list)
    depends_on: list[str] = field(default_factory=list)
    problem: str = ""  # пусто — модель ответила; иначе почему узел собран без неё


def find_env_file(start: Path) -> Path | None:
    for directory in (start, *start.parents):
        candidate = directory / ".env"
        if candidate.is_file():
            return candidate
    return None


def load_env_file(path: Path) -> None:
    """Читает .env в os.environ, не перетирая уже заданные переменные."""
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        os.environ.setdefault(key, value.strip().strip("'\""))


def parse_args(argv: list[str]) -> dict[str, Any]:
    options: dict[str, Any] = {"model": MODEL, "chars": 3500, "parallel": 3, "out": OUT_FILE, "only": None}
    errors: list[str] = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg.startswith("--") and "=" in arg:
            name, value = arg[2:].split("=", 1)
            i += 1
        elif arg.startswith("--"):
            name = arg[2:]
            if i + 1 >= len(argv):
                raise AppError(f"У флага --{name} нет значения")
            value = argv[i + 1]
            i += 2
        else:
            raise AppError(f"Лишний аргумент {arg!r}; доступны: --model --chars --parallel --out --only")
        try:
            if name == "model":
                options[name] = value
            elif name in ("chars", "parallel"):
                options[name] = int(value)
            elif name == "out":
                options[name] = Path(value)
            elif name == "only":
                options[name] = [item.strip() for item in value.split(",") if item.strip()]
            else:
                errors.append(name)
        except ValueError as exc:
            raise AppError(f"--{name} ждёт целое число, получено {value!r}") from exc
    if errors:
        raise AppError(f"Неизвестные флаги {', '.join('--' + e for e in errors)}; "
                       "доступны: --model --chars --parallel --out --only")
    if not 0 < options["parallel"] <= 4:
        raise AppError("--parallel должно быть от 1 до 4: личный тариф GigaChat отвечает 429 на 4–6 одновременных")
    if not 500 <= options["chars"] <= 12000:
        raise AppError("--chars должно быть от 500 до 12000")
    return options


def discover() -> list[Task]:
    tasks: list[Task] = []
    for path in sorted(REPO_ROOT.iterdir()):
        match = TASK_DIR.match(path.name) if path.is_dir() else None
        if match is None:
            continue
        tasks.append(Task(path.name, int(match.group(1)), int(match.group(2))))
    tasks.sort(key=lambda t: (t.week, t.number))
    if not tasks:
        raise AppError("Не найдено ни одной папки заданий wNtM")
    return tasks


def prompt_for(task: Task, readme: str, ids: list[str], chars: int) -> str:
    return (
        "Ты разбираешь учебный курс по ИИ. Ниже README одного задания.\n"
        "Ответь строго одним JSON-объектом без пояснений и без Markdown:\n"
        '{"title": "...", "summary": "...", "topics": ["..."], "depends_on": ["..."]}\n'
        "title — название задания по-русски, до 60 символов, без кода папки.\n"
        "summary — одно предложение до 170 символов: что задание делает и чему учит.\n"
        "topics — 2–4 коротких ключевых слова: технологии и приёмы (русский или английский).\n"
        "depends_on — коды заданий из списка ниже, на результаты или код которых опирается это задание; "
        "пустой список, если не опирается. Не указывай само задание и не выдумывай коды вне списка.\n"
        f"Задание: {task.id}\n"
        f"Список заданий: {', '.join(ids)}\n"
        f"README:\n{readme[:chars]}"
    )


def parse_json(text: str) -> dict[str, Any] | None:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        payload = json.loads(text[start:end + 1])
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def clean_text(value: Any, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())[:limit]


def fallback_node(task: Task, readme: str) -> None:
    """Узел без модели: заголовок README; связей не выдумываем — пусть лучше не будет."""
    if task.id in FALLBACK:
        task.title, task.summary, task.topics = FALLBACK[task.id]
        return
    heading = TITLE_FROM_HEADING.search(readme)
    task.title = clean_text(heading.group(1), 60) if heading else task.id
    task.depends_on = []


def ask_model(client: GigaChatClient, token: str, model: str, prompt: str) -> tuple[str, int]:
    """Один запрос с повтором 429/5xx; возвращает текст ответа и потраченные токены."""
    for attempt in range(3):
        try:
            response = client.chat(token, model, prompt, max_tokens=400)
        except GigaChatError as exc:
            if attempt < 2 and ("429" in str(exc) or "HTTP 5" in str(exc)):
                time.sleep(2 + attempt)
                continue
            raise
        text = ((response.get("choices") or [{}])[0].get("message") or {}).get("content", "")
        usage = response.get("usage") or {}
        tokens = int(usage.get("total_tokens") or 0)
        return text, tokens
    raise AppError("не удалось выполнить запрос")


def process(task: Task, readme: str, ids: list[str], options: dict[str, Any],
            client: GigaChatClient | None, token: str, stats: dict[str, int]) -> Task:
    if not readme:
        # У задания нет README (w1t1): модель не о чем спрашивать, иначе она сочиняет.
        fallback_node(task, readme)
        print(f"  {task.id}: {task.title} — без README, из таблицы корневого README", flush=True)
        return task
    prompt = prompt_for(task, readme, ids, options["chars"])
    try:
        payload: dict[str, Any] | None = None
        for _ in range(2):
            reply, tokens = ask_model(client, token, options["model"], prompt)
            stats["tokens"] += tokens
            payload = parse_json(reply)
            if payload is not None:
                break
        if payload is None:
            raise AppError("ответ модели не JSON")
        task.title = clean_text(payload.get("title"), 60) or task.id
        task.summary = clean_text(payload.get("summary"), 170)
        topics = payload.get("topics")
        task.topics = [clean_text(item, 30) for item in topics[:4] if clean_text(item, 30)] if isinstance(topics, list) else []
        deps = payload.get("depends_on")
        allowed = set(ids) - {task.id}
        task.depends_on = sorted({dep for dep in deps if isinstance(dep, str) and dep in allowed}) if isinstance(deps, list) else []
    except (GigaChatError, AppError) as exc:
        task.problem = str(exc)
        fallback_node(task, readme)
    print(f"  {task.id}: {task.title} — зависит от {', '.join(task.depends_on) or '—'}"
          f"{' (запасной вариант: ' + task.problem + ')' if task.problem else ''}", flush=True)
    return task


def build(options: dict[str, Any]) -> dict[str, Any]:
    env = {
        "GIGACHAT_CREDENTIALS": os.environ.get("GIGACHAT_CREDENTIALS", ""),
        "GIGACHAT_SCOPE": os.environ.get("GIGACHAT_SCOPE", DEFAULT_SCOPE),
    }
    if not env["GIGACHAT_CREDENTIALS"]:
        raise AppError("Нет GIGACHAT_CREDENTIALS: положите ключ в .env выше по дереву или в окружение")
    client = GigaChatClient(env["GIGACHAT_CREDENTIALS"], env["GIGACHAT_SCOPE"],
                            ca_cert_files=tuple(CERT_DIR / name for name in CA_CERT_FILES),
                            token_cache_file=TOKEN_CACHE_FILE)
    tasks = discover()
    ids = [task.id for task in tasks]
    print(f"Заданий: {len(tasks)}, модель: {options['model']}, до {options['chars']} символов README на задание", flush=True)
    started = time.monotonic()
    readmes = {task.id: (REPO_ROOT / task.id / "README.md").read_text(encoding="utf-8")
               if (REPO_ROOT / task.id / "README.md").is_file() else "" for task in tasks}
    only = set(options["only"] or [])
    if only:
        unknown = sorted(only - set(ids))
        if unknown:
            raise AppError(f"В --only неизвестные задания: {', '.join(unknown)}")
        tasks = [task for task in tasks if task.id in only]
    previous: dict[str, Any] = {}
    token = ""
    if any(readmes[task.id] for task in tasks):
        try:
            token = client.get_access_token()
        except GigaChatError as exc:
            raise AppError(f"Авторизация GigaChat: {exc}") from exc
    stats = {"tokens": 0}
    with ThreadPoolExecutor(max_workers=min(options["parallel"], max(1, len(tasks)))) as pool:
        futures = [pool.submit(process, task, readmes[task.id], ids, options, client, token, stats) for task in tasks]
        for future in futures:
            future.result()
    print(f"Готово за {time.monotonic() - started:.0f} с, токенов потрачено: {stats['tokens']}", flush=True)
    nodes = [{"id": t.id, "week": t.week, "number": t.number, "title": t.title,
              "summary": t.summary, "topics": t.topics, "depends_on": t.depends_on} for t in tasks]
    if only:
        if not options["out"].is_file():
            raise AppError(f"--only требует уже собранной карты в {options['out']}")
        previous = json.loads(options["out"].read_text(encoding="utf-8"))
        replaced = {node["id"] for node in nodes}
        nodes = [node for node in previous.get("nodes", []) if node["id"] not in replaced] + nodes
    nodes.sort(key=lambda node: (node["week"], node["number"]))
    return {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": options["model"],
        "nodes": nodes,
        "edges": [{"from": node["id"], "to": dep} for node in nodes for dep in node["depends_on"]],
    }


def main(argv: list[str]) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        options = parse_args(argv)
        env_file = find_env_file(HERE)
        if env_file is not None:
            load_env_file(env_file)
        payload = build(options)
    except AppError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    out = options["out"]
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    nodes, edges = payload["nodes"], payload["edges"]
    print(f"Карта: {len(nodes)} заданий, {len(edges)} связей → {out}")
    print(f"Без связей: {sum(1 for n in nodes if not n['depends_on'])} заданий; "
          f"связей между неделями: {sum(1 for e in edges if e['from'][1] != e['to'][1])}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
