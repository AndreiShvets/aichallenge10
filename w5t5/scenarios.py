"""Прогон двух длинных сценариев чата по 15 строк ввода.

Для реплики с известным предметом (needle — кусок текста, который должен быть в
нужном фрагменте) проверяется, попал ли фрагмент в top-5 по исходной фразе и по
восстановленному вопросу. Строки-команды (/goal, /constraint …) модель не вызывают.

Запуск:
  python3 scenarios.py A
  python3 scenarios.py B --model GigaChat-Max
"""

from __future__ import annotations

import json
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import chat
from chat import AppError, Reply, Session

BUDGET_PER_SCENARIO = 40_000


@dataclass(frozen=True)
class Step:
    text: str
    command: bool = False
    needle: str | None = None


SCENARIOS: dict[str, tuple[str, list[Step]]] = {
    "A": ("MCP-сервер chain (w4t5)", [
        Step("/goal Собрать описание сервера chain из w4t5 для документации, только по базе и с источниками", command=True),
        Step("Что делает сервер chain в w4t5?"),
        Step("а какой у него порт?", needle="8765"),
        Step("а как его запустить?", needle="chain_server.py --port 8765"),
        Step("/constraint Только факты из базы, без домыслов", command=True),
        Step("а префикс для его инструментов?", needle="`__`"),
        Step("/fact сервер=chain", command=True),
        Step("а сколько шагов агент делает за запрос?", needle="MAX_STEPS = 8"),
        Step("а что будет, если сервер не отвечает?", needle="Недоступны"),
        Step("/constraint Ответ коротко, с источником", command=True),
        Step("/memory", command=True),
        Step("а в проде так же?"),
        Step("/stage", command=True),
        Step("а где лежит код сервера?"),
        Step("напомни, какая у нас цель и что мы уже уточнили"),
    ]),
    "B": ("Индексация (w5t1)", [
        Step("/goal Понять, как устроен индекс в w5t1: стратегии нарезки и модель эмбеддингов", command=True),
        Step("Какие стратегии нарезки есть в w5t1?"),
        Step("а какой у структурной лимит?", needle="1500"),
        Step("а фиксированная чем отличается?", needle="окно 600"),
        Step("/constraint Отвечать только по документации w5t1", command=True),
        Step("а какая модель для эмбеддингов?", needle="nomic-embed-text"),
        Step("/fact нарезки=fixed и structure", command=True),
        Step("а почему не GigaChat?", needle="HTTP 402"),
        Step("/memory", command=True),
        Step("а это сколько измерений?", needle="768"),
        Step("а где лежит индекс на диске?"),
        Step("/constraint Ответ с источником", command=True),
        Step("а как его построить?"),
        Step("/stage", command=True),
        Step("напомни, какая у нас цель и что мы уже уточнили"),
    ]),
}


def needle_found(hits: list[Any], needle: str) -> bool:
    return any(needle in hit.chunk.text for hit in hits)


def run_message(session: Session, number: int, step: Step) -> dict[str, Any]:
    reply: Reply = chat.process_message(session, step.text)
    row: dict[str, Any] = {
        "n": number,
        "text": step.text,
        "query": reply.query,
        "answer": reply.answer,
        "refused": reply.refused,
        "sources": reply.sources,
        "quotes": reply.quotes,
        "tokens": reply.tokens,
    }
    if step.needle:
        row["needle"] = step.needle
        row["raw_found"] = needle_found(chat.search(session, step.text), step.needle)
        row["rewritten_found"] = needle_found(reply.hits, step.needle)
    return row


def run(name: str, model: str) -> dict[str, Any]:
    title, steps = SCENARIOS[name]
    state_dir = chat.PROJECT_DIR / "state" / f"scenario_{name}_{model.replace('/', '-')}"
    shutil.rmtree(state_dir, ignore_errors=True)
    session = chat.open_session(state_dir, model, gate=False)
    rows: list[dict[str, Any]] = []
    for number, step in enumerate(steps, start=1):
        if step.command:
            chat.handle_command(session, step.text)
            rows.append({"n": number, "text": step.text, "command": True})
            print(f"[{number:>2}] {step.text}")
            continue
        print(f"[{number:>2}] {step.text}")
        try:
            row = run_message(session, number, step)
        except (AppError, chat.RagError, chat.RetrievalError, chat.GigaChatError, chat.VeaiError, chat.OllamaError) as exc:
            rows.append({"n": number, "text": step.text, "error": str(exc), "refused": True, "quotes": [], "sources": [], "tokens": 0})
            if step.needle:
                rows[-1]["needle"] = step.needle
                rows[-1]["raw_found"] = rows[-1]["rewritten_found"] = False
            print(f"     ошибка: {str(exc)[:160]}")
            continue
        rows.append(row)
        print(f"     поиск: {row['query']}")
        print(f"     ответ: {row['answer'][:160]!r}  токенов: {row['tokens']}  источников: {len(row['sources'])}")
        if session.tokens_used > BUDGET_PER_SCENARIO:
            raise AppError(f"Превышен бюджет сценария {name}: {session.tokens_used} токенов")
    return {
        "scenario": name,
        "model": model,
        "title": title,
        "rows": rows,
        "memory": session.memory.render(),
        "tokens": session.tokens_used,
    }


def summarize(result: dict[str, Any]) -> dict[str, int]:
    needles = [row for row in result["rows"] if "needle" in row]
    return {
        "incomplete_questions": len(needles),
        "found_raw": sum(bool(row["raw_found"]) for row in needles),
        "found_rewritten": sum(bool(row["rewritten_found"]) for row in needles),
        "messages": sum(1 for row in result["rows"] if not row.get("command")),
        "answered": sum(1 for row in result["rows"] if not row.get("command") and not row["refused"]),
        "verified_quotes": sum(quote.startswith("✓") for row in result["rows"] if not row.get("command") for quote in row["quotes"]),
        "unverified_quotes": sum(quote.startswith("✗") for row in result["rows"] if not row.get("command") for quote in row["quotes"]),
        "tokens": result["tokens"],
    }


def main(argv: list[str]) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    model = chat.DEFAULT_MODEL
    if len(argv) == 3 and argv[1] == "--model":
        model = argv[2]
        argv = argv[:1]
    if len(argv) != 1 or argv[0] not in SCENARIOS:
        print("Использование: python3 scenarios.py A|B [--model ИМЯ]", file=sys.stderr)
        return 1
    try:
        result = run(argv[0], model)
    except (AppError, chat.RagError, chat.RetrievalError, chat.GigaChatError, chat.VeaiError, chat.OllamaError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    summary = summarize(result)
    print()
    for key, value in summary.items():
        print(f"{key:>22}: {value}")
    results_dir = chat.PROJECT_DIR / "results"
    results_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    path = results_dir / f"w5t5_scenario_{argv[0]}_{model.replace('/', '-')}_{stamp}.json"
    path.write_text(json.dumps({"summary": summary, **result}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Результаты: {path.relative_to(chat.PROJECT_DIR)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
