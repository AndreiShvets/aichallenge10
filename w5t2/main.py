"""Контрольный прогон RAG: 10 вопросов без RAG и с RAG, разбор ошибок поиска и генерации.

Запуск:
  python3 main.py                     # оба индекса, GigaChat, все 10 вопросов
  python3 main.py --index structure   # один индекс
  python3 main.py --limit 3           # первые N вопросов (для быстрой проверки)

Исход вопроса с RAG — один из:
  верно                — ответ содержит ожидаемые факты;
  промах поиска        — нужного документа нет в top-K, модель не видела ответа;
  промах генерации     — нужный документ в top-K был, ответ неверный;
  честный отказ        — модель сказала «в фрагментах нет ответа» (не выдумала).
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from gigachat_client import DEFAULT_SCOPE, GigaChatClient, GigaChatError, TOKEN_CACHE_FILE, default_ca_cert_files
from judge import is_answer_correct, is_correct, says_no_answer
from ollama_client import OllamaClient, OllamaError
from rag import Hit, RagError, ask, build_rag_prompt, load_entries, search

PROJECT_DIR = Path(__file__).resolve().parent
QUESTIONS_FILE = PROJECT_DIR / "questions.json"
RESULTS_DIR = PROJECT_DIR / "results"
DEFAULT_MODEL = "GigaChat"
DEFAULT_TOP = 5
STRATEGIES = ("structure", "fixed")
OUTCOME_OK = "верно"
OUTCOME_SEARCH = "промах поиска"
OUTCOME_GENERATION = "промах генерации"


class AppError(RuntimeError):
    """Ошибка сценария: нет ключа, нет вопросов, неверные аргументы."""


@dataclass(frozen=True)
class Question:
    id: int
    question: str
    source: str
    expected: list[list[str]]
    # Второй документ, где факт тоже есть: ответ из него считается верным поиском.
    also: list[str] = field(default_factory=list)

    def sources(self) -> set[str]:
        return {self.source, *self.also}


@dataclass
class Row:
    """Итог по одному вопросу в одном индексе."""

    strategy: str
    question_id: int
    plain_ok: bool
    plain_text: str
    rag_ok: bool
    rag_text: str
    doc_found: bool
    doc_rank: int | None
    top_sources: list[str]
    outcome: str
    prompt_tokens: int
    completion_tokens: int


def load_questions(path: Path = QUESTIONS_FILE) -> list[Question]:
    if not path.is_file():
        raise AppError(f"Нет файла с вопросами: {path}")
    return [Question(**item) for item in json.loads(path.read_text(encoding="utf-8"))]


def find_fact_chunk(hits: list[Hit], question: Question) -> int | None:
    """Место первого чанка из нужного документа, в котором есть ожидаемые факты.

    Одного совпадения документа мало: документ может содержать ответ в другом разделе,
    а чанк с фактом выпасть из top-K. Поиск считается найденным только по чанку с фактом.
    """
    return next(
        (index + 1 for index, hit in enumerate(hits)
         if hit.source in question.sources() and is_correct(hit.text, question.expected)),
        None,
    )


def classify(rank: int | None, correct: bool) -> str:
    """Исход вопроса с RAG: поиск не нашёл факт (промах поиска) или нашёл, но ответ неверный (промах генерации).

    Отказ модели тоже промах генерации, если факт был в выдаче. Он отмечается отдельно в сводке.
    """
    if correct:
        return OUTCOME_OK
    if rank is None:
        return OUTCOME_SEARCH
    return OUTCOME_GENERATION


def run_question(
    question: Question,
    strategy: str,
    entries: list[dict[str, Any]],
    ollama: OllamaClient,
    client: GigaChatClient,
    token: str,
    model: str,
    top: int,
) -> Row:
    plain = ask(client, token, model, question.question)
    hits = search(ollama, entries, question.question, top)
    rag = ask(client, token, model, build_rag_prompt(question.question, hits))
    rag_correct = is_answer_correct(rag.text, question.expected)
    rank = find_fact_chunk(hits, question)
    outcome = classify(rank, rag_correct)
    return Row(
        strategy=strategy,
        question_id=question.id,
        plain_ok=is_answer_correct(plain.text, question.expected),
        plain_text=plain.text,
        rag_ok=rag_correct,
        rag_text=rag.text,
        doc_found=rank is not None,
        doc_rank=rank,
        top_sources=[hit.source for hit in hits],
        outcome=outcome,
        prompt_tokens=plain.prompt_tokens + rag.prompt_tokens,
        completion_tokens=plain.completion_tokens + rag.completion_tokens,
    )


def run(strategies: list[str], limit: int | None, top: int, model: str) -> list[Row]:
    questions = load_questions()[:limit]
    ollama = OllamaClient()
    client = GigaChatClient(
        credentials=_credentials(),
        scope=os.environ.get("GIGACHAT_SCOPE", "").strip() or DEFAULT_SCOPE,
        ca_cert_files=default_ca_cert_files(),
        token_cache_file=TOKEN_CACHE_FILE,
    )
    token = client.get_access_token()
    rows: list[Row] = []
    for strategy in strategies:
        entries = load_entries(strategy)
        for question in questions:
            row = run_question(question, strategy, entries, ollama, client, token, model, top)
            rows.append(row)
            print(f"[{strategy}] {question.id:>2}  {row.outcome}  (поиск: {_rank_text(row)})")
    return rows


def _rank_text(row: Row) -> str:
    return f"место {row.doc_rank}" if row.doc_rank else "документа нет в top-K"


def find_env_file(start: Path) -> Path:
    for directory in (start, *start.parents):
        candidate = directory / ".env"
        if candidate.is_file():
            return candidate
    raise AppError(f"Файл .env не найден ни в {start}, ни в его родительских папках.")


def load_env_file(path: Path) -> None:
    """Читает .env в os.environ, не перетирая уже заданные переменные."""
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def _credentials() -> str:
    load_env_file(find_env_file(PROJECT_DIR))
    credentials = os.environ.get("GIGACHAT_CREDENTIALS")
    if not credentials:
        raise AppError("В .env не найден ключ GIGACHAT_CREDENTIALS.")
    return credentials


def rescore(path: Path, top: int) -> list[Row]:
    """Пересчитывает проверки по уже сохранённым ответам модели, без новых запросов к GigaChat.

    Нужно, когда меняется судья или эталон: ответы остаются теми же, а метрика — новой.
    Поиск повторяется локально через Ollama, поэтому токены GigaChat не тратятся.
    """
    questions = {question.id: question for question in load_questions()}
    ollama = OllamaClient()
    rows: list[Row] = []
    for old in json.loads(path.read_text(encoding="utf-8"))["rows"]:
        question = questions[old["question_id"]]
        entries = load_entries(old["strategy"])
        hits = search(ollama, entries, question.question, top)
        plain_ok = is_answer_correct(old["plain_text"], question.expected)
        rag_ok = is_answer_correct(old["rag_text"], question.expected)
        rank = find_fact_chunk(hits, question)
        rows.append(Row(
            strategy=old["strategy"],
            question_id=question.id,
            plain_ok=plain_ok,
            plain_text=old["plain_text"],
            rag_ok=rag_ok,
            rag_text=old["rag_text"],
            doc_found=rank is not None,
            doc_rank=rank,
            top_sources=[hit.source for hit in hits],
            outcome=classify(rank, rag_ok),
            prompt_tokens=old["prompt_tokens"],
            completion_tokens=old["completion_tokens"],
        ))
    return rows


def summarize(rows: list[Row]) -> dict[str, Any]:
    by_strategy: dict[str, Any] = {}
    for strategy in sorted({row.strategy for row in rows}):
        part = [row for row in rows if row.strategy == strategy]
        by_strategy[strategy] = {
            "questions": len(part),
            "plain_correct": sum(row.plain_ok for row in part),
            "rag_correct": sum(row.rag_ok for row in part),
            "doc_found": sum(row.doc_found for row in part),
            "search_miss": sum(row.outcome == OUTCOME_SEARCH for row in part),
            "generation_miss": sum(row.outcome == OUTCOME_GENERATION for row in part),
            "refusal": sum(says_no_answer(row.rag_text) for row in part),
            "tokens": sum(row.prompt_tokens + row.completion_tokens for row in part),
        }
    return by_strategy


def print_report(rows: list[Row], questions: list[Question]) -> None:
    for strategy in sorted({row.strategy for row in rows}):
        print(f"\n== индекс: {strategy}")
        headers = ["№", "без RAG", "с RAG", "поиск", "исход"]
        table = []
        for row in [r for r in rows if r.strategy == strategy]:
            table.append([
                str(row.question_id),
                _mark(row.plain_ok),
                _mark(row.rag_ok),
                _rank_text(row),
                row.outcome,
            ])
        print_table(headers, table)
    print("\n== сводка")
    print(json.dumps(summarize(rows), ensure_ascii=False, indent=2))


def _mark(ok: bool) -> str:
    return "да" if ok else "нет"


def print_table(headers: list[str], rows: list[list[str]]) -> None:
    widths = [max(len(header), *(len(row[i]) for row in rows)) for i, header in enumerate(headers)]
    print(" | ".join(header.ljust(widths[i]) for i, header in enumerate(headers)))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(" | ".join(value.ljust(widths[i]) for i, value in enumerate(row)))


def save_results(rows: list[Row], model: str, top: int) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    path = RESULTS_DIR / f"w5t2_{model}_{stamp}.json"
    payload = {
        "model": model,
        "top": top,
        "summary": summarize(rows),
        "rows": [asdict(row) for row in rows],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def parse_args(argv: list[str]) -> dict[str, Any]:
    options: dict[str, Any] = {
        "strategies": list(STRATEGIES), "limit": None, "top": DEFAULT_TOP, "model": None, "rescore": None,
    }
    index = 0
    while index < len(argv):
        arg = argv[index]
        name, sep, value = arg.partition("=")
        if name not in ("--index", "--limit", "--top", "--model", "--rescore"):
            raise AppError(f"Неизвестный аргумент {name}. Доступны: --index, --limit, --top, --model, --rescore.")
        if not sep:
            index += 1
            if index >= len(argv):
                raise AppError(f"Аргумент {name} требует значение.")
            value = argv[index]
        if name == "--index":
            if value not in STRATEGIES:
                raise AppError("--index: structure или fixed.")
            options["strategies"] = [value]
        elif name == "--limit":
            options["limit"] = int(value)
        elif name == "--top":
            options["top"] = int(value)
        elif name == "--rescore":
            options["rescore"] = value
        else:
            options["model"] = value
        index += 1
    return options


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        options = parse_args(sys.argv[1:] if argv is None else argv)
        if options["rescore"]:
            source = Path(options["rescore"])
            rows = rescore(source, options["top"])
            print_report(rows, load_questions())
            path = save_results(rows, json.loads(source.read_text(encoding="utf-8"))["model"], options["top"])
            print(f"\nПересчитано: {path.relative_to(PROJECT_DIR)}")
            return 0
        model = options["model"] or os.environ.get("GIGACHAT_MODEL", "").strip() or DEFAULT_MODEL
        rows = run(options["strategies"], options["limit"], options["top"], model)
        print_report(rows, load_questions())
        path = save_results(rows, model, options["top"])
        print(f"\nРезультаты: {path.relative_to(PROJECT_DIR)}")
        return 0
    except (AppError, RagError, GigaChatError, OllamaError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
