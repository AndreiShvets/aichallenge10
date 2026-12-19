"""Живая проверка сценариев w7t2: два инструмента подряд, уточнение, отказ инструмента, отказ пользователя.

Запуск: python3 w7t2/live_check.py --in-process (агент в этом процессе, расход токенов из usage ответов
GigaChat) или python3 w7t2/live_check.py --base http://127.0.0.1:8081 (против работающего бэкенда).
Нужны ключ GIGACHAT_CREDENTIALS в .env и локальный Ollama с nomic-embed-text.

Ошибки не прерывают прогон: собираются и печатаются в конце, чтобы один прогон дал все свидетельства.
Заявка не того инструмента, что ожидается, отклоняется — данные портиться не должны.
"""

from __future__ import annotations

import atexit
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parent.parent / "w7t1" / "backend"
CLIENT = "livecheckw7t2" + str(int(time.time()))[-6:]
HDR = {"Content-Type": "application/json", "X-Client-Id": CLIENT}
STATE: dict[str, Any] = {"conversation": None}
FAILURES: list[str] = []
AGENT: Any = None


def parse_args(argv: list[str]) -> dict[str, str]:
    """--in-process или --base URL; неизвестный аргумент — ошибка с перечнем доступных."""
    options = {"in-process": "", "base": "http://127.0.0.1:8081"}
    index = 0
    while index < len(argv):
        arg = argv[index]
        key, _, value = arg.partition("=")
        if key in ("--in-process", "--base"):
            options[key[2:]] = value or ("1" if key == "--in-process" else argv[index + 1])
            index += 1 if value or key == "--in-process" else 2
            continue
        raise SystemExit(f"Неизвестный аргумент {arg}. Доступны: --in-process, --base URL")
    return options


def start_in_process() -> None:
    """Агент в этом процессе: счётчик токенов по usage ответов GigaChat, заметки — во временный файл."""
    global AGENT
    sys.path.insert(0, str(BACKEND_DIR))
    from agent import build_agent
    from assistant import build_assistant
    from config import load_settings
    from gigachat_client import GigaChatClient

    usage = {"calls": 0, "prompt": 0, "completion": 0}
    original = GigaChatClient.chat_messages

    def spy(self: Any, access_token: str | None, body: dict[str, Any]) -> dict[str, Any]:
        data = original(self, access_token, body)
        usage["calls"] += 1
        usage["prompt"] += data.get("usage", {}).get("prompt_tokens", 0)
        usage["completion"] += data.get("usage", {}).get("completion_tokens", 0)
        return data

    GigaChatClient.chat_messages = spy  # type: ignore[method-assign]
    notes_file = Path("/tmp/w7t2_live_notes.json")
    notes_file.unlink(missing_ok=True)
    os.environ["NOTES_FILE"] = str(notes_file)
    settings = load_settings()
    AGENT = build_agent(settings, build_assistant(settings))
    print(f"агент в процессе: модель {AGENT.model.model}")
    atexit.register(lambda: print(f"расход GigaChat ({AGENT.model.model}): {usage['calls']} вызовов, "
                                  f"{usage['prompt'] + usage['completion']} токенов"))


def call(path: str, body: dict[str, Any] | None = None, base: str = "") -> tuple[int, dict[str, Any]]:
    """POST/GET к бэкенду или прямой вызов агента — ответы той же формы, что в HTTP."""
    if AGENT is not None:
        if path == "/api/chat":
            return 200, AGENT.chat(CLIENT, body["message"], body.get("conversation_id"))  # type: ignore[index]
        if path == "/api/chat/confirm":
            return 200, AGENT.confirm(CLIENT, body["conversation_id"], body["pending_id"], body["accept"])  # type: ignore[index]
        if path == "/api/notes":
            return 200, {"notes": AGENT.notes.list(CLIENT), "total": 0}
        return 200, {"tools": AGENT.registry.describe()}
    request = urllib.request.Request(base + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers=HDR, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(request, timeout=900) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def chat(label: str, message: str, base: str) -> dict[str, Any] | None:
    body: dict[str, Any] = {"message": message}
    if STATE["conversation"]:
        body["conversation_id"] = STATE["conversation"]
    started = time.time()
    code, data = call("/api/chat", body, base)
    print(f"\n>>> [{label}] {message}")
    if code != 200:
        print(f"!!! HTTP {code}: {data}")
        FAILURES.append(f"{label}: HTTP {code} {data}")
        return None
    STATE["conversation"] = data["conversation_id"]
    for item in data["tool_log"]:
        print(f"    {item['tool']}({item['arguments'][:160]}) -> {item['outcome']}: {item['summary']}")
    if data.get("pending"):
        print(f"    PENDING {data['pending']['tool']} «{data['pending']['title']}»")
    print(f"    status={data['status']} steps={data['steps']} {time.time() - started:.0f}s")
    print(f"    reply: {data['reply']}")
    return data


def confirm(label: str, data: dict[str, Any], expected: str, base: str, accept: bool = True) -> dict[str, Any] | None:
    pending = data.get("pending")
    if data["status"] != "confirm" or not pending:
        FAILURES.append(f"{label}: ожидалась заявка {expected}, статус {data['status']}")
        print(f"!!! {label}: ожидалась заявка {expected}, получен статус {data['status']}")
        return None
    if pending["tool"] != expected:
        print(f"!!! {label}: модель предлагает {pending['tool']} вместо {expected} — отклоняю")
        FAILURES.append(f"{label}: предложено {pending['tool']} вместо {expected}")
        call("/api/chat/confirm", {"conversation_id": data["conversation_id"], "pending_id": pending["id"], "accept": False}, base)
        return None
    code, result = call("/api/chat/confirm", {"conversation_id": data["conversation_id"],
                                              "pending_id": pending["id"], "accept": accept}, base)
    print(f"\n>>> [{label}] confirm accept={accept} -> HTTP {code}")
    if code != 200:
        print(f"!!! {result}")
        FAILURES.append(f"{label}: confirm HTTP {code}")
        return None
    for item in result["tool_log"]:
        print(f"    {item['tool']} -> {item['outcome']}: {item['summary']}")
    print(f"    status={result['status']} steps={result['steps']}\n    reply: {result['reply']}")
    return result


def notes(base: str) -> list[dict[str, Any]]:
    _, data = call("/api/notes", None, base)
    items = data["notes"]
    print(f"\n    заметок у клиента: {len(items)}: " + "; ".join(f"#{n['id']} «{n['title']}»" for n in items))
    return items


def check(label: str, condition: bool, what: str) -> None:
    if not condition:
        FAILURES.append(f"{label}: {what}")
        print(f"!!! {label}: {what}")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    options = parse_args(sys.argv[1:])
    base = options["base"]
    if options["in-process"]:
        start_in_process()
    _, tools = call("/api/tools", None, base)
    print(f"tools: {[t['name'] for t in tools['tools']]}")

    # S1: два инструмента подряд — поиск в курсе + создание заметки (с подтверждением)
    s1 = chat("S1", "Найди в курсе, какую конфигурацию локальной модели выбрали в w6t4, и сохрани заметку "
                    "с кратким выводом — не больше двух предложений.", base)
    if s1:
        check("S1", s1["tool_log"][0]["tool"] == "search_course", f"первый инструмент {s1['tool_log'][:1]}")
        s1c = confirm("S1", s1, "create_note", base)
        if s1c:
            check("S1", s1c["tool_log"][-1]["outcome"] == "ok", "create_note не выполнен")
    items = notes(base)
    saved_id = next((n["id"] for n in items if "qwen" in (n["title"] + n["text"]).lower()), None)
    check("S1", saved_id is not None, "заметка с конфигурацией не найдена")

    # S1b: в курсе слова FAISS почти нет — помощник обязан честно сказать это, а не спрашивать пользователя
    s1b = chat("S1b", "Найди в курсе, что такое FAISS", base)
    if s1b:
        check("S1b", s1b["status"] == "answer" and "ask_user(" not in s1b["reply"] and "?" not in s1b["reply"],
              f"status={s1b['status']}")

    # Подготовка S2: две заметки, обе про порты
    for title, text in (("Порты в Docker Compose", "ports в compose пробрасывают порт хоста в контейнер"),
                        ("Порты в Caddyfile", "site :80 слушает порт 80, handle /api/* идёт в бэкенд")):
        result = chat("S2-prep", f"Сохрани заметку «{title}» с текстом: {text}", base)
        if result:
            confirm("S2-prep", result, "create_note", base)
    items = notes(base)
    check("S2-prep", sum("порт" in n["title"].lower() for n in items) == 2, "двух заметок про порты нет")
    check("S2-prep", saved_id is None or any(n["id"] == saved_id and "qwen" in (n["title"] + n["text"]).lower()
                                            for n in items), "заметка из S1 повреждена")

    # S2: данных не хватает — две заметки про порты, помощник обязан уточнить
    s2 = chat("S2", "Удали заметку про порты", base)
    if s2:
        check("S2", not (s2["status"] == "confirm" and "Caddyfile" not in json.dumps(s2, ensure_ascii=False).lower()),
              f"удалил без уточнения: status={s2['status']}")
        if s2["status"] == "clarify":
            s2b = chat("S2-ответ", "Ту, что про Caddyfile", base)
            if s2b:
                confirm("S2", s2b, "delete_note", base)
    items = notes(base)
    check("S2", sum("порт" in n["title"].lower() for n in items) == 1 and any("Compose" in n["title"] for n in items),
          "после удаления должна остаться одна заметка про порты (Compose)")

    # S3: отказ инструмента — выдуманный идентификатор
    s3 = chat("S3", "Покажи заметку с идентификатором n_000000", base)
    if s3:
        check("S3", any(c["outcome"] == "error" for c in s3["tool_log"]), "инструмент не вернул ошибку")
        check("S3", any(word in s3["reply"].lower() for word in ("не найден", "не наш", "не существует", "нет такой")),
              "ответ не сообщает об ошибке")

    # S4: отказ пользователя — ничего не меняется
    s4 = chat("S4", f"Удали заметку {saved_id}" if saved_id else "Удали заметку про Caddyfile", base)
    if s4:
        confirm("S4", s4, "delete_note", base, accept=False)
    items = notes(base)
    check("S4", saved_id is None or any(n["id"] == saved_id for n in items), "заметка удалена несмотря на отказ")

    print("\n" + ("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ" if not FAILURES else "ОШИБКИ:\n  - " + "\n  - ".join(FAILURES)))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
