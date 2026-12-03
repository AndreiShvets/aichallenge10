"""Индексация документов: нарезка двумя способами, эмбеддинги, индекс и поиск.

Команды:
  python3 main.py build                 — построить оба индекса и сохранить сравнение
  python3 main.py compare               — вывести сравнение нарезок из сохранённого файла
  python3 main.py search "запрос" [--strategy fixed|structure] [--top N]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from chunking import FIXED_SIZE, MAX_STRUCTURAL_SIZE, STRATEGY_FIXED, STRATEGY_STRUCTURE, Chunk, chunk_fixed, chunk_structure
from compare import StrategyStats, compare
from corpus import load_corpus
from index import INDEX_DIR, build_index, embed_query, load_index, save_index, search
from ollama_client import OllamaClient, OllamaError

COMPARE_FILE = INDEX_DIR / "compare.json"
DEFAULT_TOP = 5
SNIPPET_CHARS = 160


class AppError(RuntimeError):
    """Ошибка сценария: неверные аргументы или нет индекса."""


def build(client: OllamaClient) -> int:
    documents = load_corpus()
    print(f"Корпус: {len(documents)} документов, {sum(len(d.text) for d in documents)} символов")
    results = []
    for strategy, chunker, limit in (
        (STRATEGY_FIXED, chunk_fixed, FIXED_SIZE),
        (STRATEGY_STRUCTURE, chunk_structure, MAX_STRUCTURAL_SIZE),
    ):
        chunks = [chunk for document in documents for chunk in chunker(document)]
        index = build_index(chunks, strategy, client)
        path = save_index(index)
        print(f"{strategy}: {len(chunks)} чанков → {path.name}")
        results.append(compare(documents, chunks, strategy, limit))
    COMPARE_FILE.write_text(json.dumps([vars(item) for item in results], ensure_ascii=False, indent=2),
                            encoding="utf-8")
    print_comparison(results)
    return 0


def print_comparison(stats: list) -> None:
    headers = ["метрика", *[item.strategy for item in stats]]
    rows = [
        ["чанков", *[item.count for item in stats]],
        ["мин / медиана / макс, символов", *[f"{item.min_size} / {item.median_size:.0f} / {item.max_size}" for item in stats]],
        ["больше лимита", *[item.over_limit for item in stats]],
        ["обрыв предложения (проза)", *[item.sentence_breaks for item in stats]],
        ["обрыв функции/класса (код не парсится)", *[item.function_breaks for item in stats]],
        ["обрыв таблицы", *[item.table_breaks for item in stats]],
        ["обрыв списка", *[item.list_breaks for item in stats]],
        ["без заголовка раздела", *[item.no_heading for item in stats]],
        ["код без сигнатуры", *[item.no_signature for item in stats]],
    ]
    print_table(headers, rows)


def print_table(headers: list[str], rows: list[list[object]]) -> None:
    cells = [[str(value) for value in row] for row in rows]
    widths = [max(len(str(header)), *(len(row[i]) for row in cells)) for i, header in enumerate(headers)]
    print(" | ".join(str(header).ljust(widths[i]) for i, header in enumerate(headers)))
    print("-+-".join("-" * width for width in widths))
    for row in cells:
        print(" | ".join(value.ljust(widths[i]) for i, value in enumerate(row)))


def compare_saved() -> int:
    if not COMPARE_FILE.is_file():
        raise AppError("Сравнения ещё нет: сначала запустите build.")
    items = [StrategyStats(**item) for item in json.loads(COMPARE_FILE.read_text(encoding="utf-8"))]
    print_comparison(items)
    return 0


def run_search(query: str, strategy: str, top: int, client: OllamaClient) -> int:
    index = load_index(strategy)
    vector = embed_query(client, query)
    print(f"Запрос: {query}  (индекс: {strategy}, чанков: {len(index.entries)})\n")
    for rank, (score, entry) in enumerate(search(index, vector, top), start=1):
        chunk: Chunk = entry.chunk
        where = f"{chunk.source} — {chunk.section or chunk.title}"
        print(f"{rank}. {score:.3f}  {where}  [{chunk.chunk_id}]")
        print(f"   {_snippet(chunk.text)}\n")
    return 0


def _snippet(text: str) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= SNIPPET_CHARS else flat[:SNIPPET_CHARS - 1] + "…"


def parse_args(args: list[str]) -> tuple[str, list[str], dict[str, str]]:
    """Ручной разбор: команда, позиционные аргументы и --flag=value / --flag value."""
    if not args:
        raise AppError("Укажите команду: build, compare или search.")
    command, rest = args[0], args[1:]
    positional: list[str] = []
    options: dict[str, str] = {}
    known = {"--strategy", "--top"}
    index = 0
    while index < len(rest):
        arg = rest[index]
        if arg.startswith("--"):
            name, sep, value = arg.partition("=")
            if name not in known:
                raise AppError(f"Неизвестный аргумент {name}. Доступны: {', '.join(sorted(known))}.")
            if not sep:
                index += 1
                if index >= len(rest):
                    raise AppError(f"Аргумент {name} требует значение.")
                value = rest[index]
            options[name] = value
        else:
            positional.append(arg)
        index += 1
    return command, positional, options


def main(argv: list[str] | None = None) -> int:
    try:
        command, positional, options = parse_args(sys.argv[1:] if argv is None else argv)
        client = OllamaClient()
        if command == "build":
            return build(client)
        if command == "compare":
            return compare_saved()
        if command == "search":
            if not positional:
                raise AppError("Укажите запрос: search \"текст\".")
            strategy = options.get("--strategy", STRATEGY_STRUCTURE)
            if strategy not in (STRATEGY_FIXED, STRATEGY_STRUCTURE):
                raise AppError("--strategy: fixed или structure.")
            top = int(options.get("--top", DEFAULT_TOP))
            return run_search(" ".join(positional), strategy, top, client)
        raise AppError(f"Неизвестная команда {command}. Доступны: build, compare, search.")
    except (AppError, OllamaError, FileNotFoundError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
