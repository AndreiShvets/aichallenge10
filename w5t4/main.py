"""RAG с источниками, цитатами и правилом «не знаю» — прогон на вопросах и ловушках.

Запуск:
  python3 main.py                  # 10 вопросов и 5 ловушек, GigaChat, стратегия structure
  python3 main.py --limit 2        # первые N вопросов и ловушек
  python3 main.py --no-llm         # только поиск и проверка структуры, без токенов
  python3 main.py --gate           # с проверкой релевантности перед ответом

Для каждого вопроса фиксируется: есть ли источники и цитаты, подтверждены ли цитаты
исходным чанком. Для ловушек — отказ ассистента («не знаю») или выдуманный ответ.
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
from judge import is_answer_correct, is_correct
from ollama_client import OllamaClient, OllamaError
from pipeline import CONFIGS, retrieve
from rag import DONT_KNOW_REPLY, Answer, RagError, ask, is_refusal
from retrieval import Bm25Index, Chunk, RetrievalError, load_chunks
from verify import verify_quote

PROJECT_DIR = Path(__file__).resolve().parent
QUESTIONS_FILE = PROJECT_DIR / "questions.json"
TRAPS_FILE = PROJECT_DIR / "traps.json"
RESULTS_DIR = PROJECT_DIR / "results"
DEFAULT_MODEL = "GigaChat"
STRATEGY = "structure"
CONFIG_NAME = "vector+bm25+filter"


class AppError(RuntimeError):
    """Ошибка сценария: нет ключа, нет файла с вопросами, неверные аргументы."""


@dataclass(frozen=True)
class Question:
    id: int
    question: str
    source: str | None
    expected: list[list[str]]


@dataclass
class Row:
    kind: str
    question_id: int
    question: str
    answer: str
    refused: bool
    has_sources: bool
    has_quotes: bool
    quotes_total: int
    quotes_verified: int
    answer_matches_quotes: bool | None
    fact_in_answer: bool | None
    fabricated: bool | None
    prompt_tokens: int
    completion_tokens: int
    gate_verdict: str = "off"
    gate_raw: str = ""
    refusal_source: str = "none"
    error: str = ""
    quotes: list[dict[str, Any]] = field(default_factory=list)


def load_questions(path: Path) -> list[Question]:
    if not path.is_file():
        raise AppError(f"Нет файла: {path}")
    return [
        Question(
            id=item["id"],
            question=item["question"],
            source=item.get("source"),
            expected=item.get("expected", []),
        )
        for item in json.loads(path.read_text(encoding="utf-8"))
    ]


def run_row(
    kind: str,
    question: Question,
    chunks: list[Chunk],
    bm25: Bm25Index,
    ollama: OllamaClient,
    client: GigaChatClient | None,
    token: str | None,
    model: str,
    relevance_gate: bool,
) -> Row:
    config = next(item for item in CONFIGS if item.name == CONFIG_NAME)
    retrieved = retrieve(config, question.question, question.question, chunks, bm25, ollama)
    context = [hit.chunk for hit in retrieved.hits]
    if client is None or token is None:
        return Row(kind, question.id, question.question, "", False, False, False, 0, 0, None, None, None, 0, 0)
    try:
        answer: Answer = ask(client, token, model, question.question, context, relevance_gate=relevance_gate)
    except (RagError, GigaChatError) as exc:
        return Row(kind, question.id, question.question, "", False, False, False, 0, 0, None, None, None, 0, 0,
                   error=str(exc))
    return score_row(kind, question, answer, context)


def score_row(kind: str, question: Question, answer: Answer, context: list[Chunk]) -> Row:
    by_id = {chunk.chunk_id: chunk for chunk in context}
    verified = [verify_quote(quote, by_id) for quote in answer.quotes]
    has_sources = bool(answer.quotes) and all(quote.source and quote.chunk_id for quote in answer.quotes)
    has_quotes = bool(answer.quotes)
    refused = answer.refused or is_refusal(answer.text)
    refusal_source = refusal_origin(refused, answer.gate_verdict)
    fact_in_answer = is_answer_correct(answer.text, question.expected) if question.expected else None
    fabricated = None
    if kind == "trap":
        # На ловушке честный ответ — отказ. Ответ без отказа считаем выдумкой.
        fabricated = not refused
    return Row(
        kind=kind,
        question_id=question.id,
        question=question.question,
        answer=answer.text,
        refused=refused,
        has_sources=has_sources,
        has_quotes=has_quotes,
        quotes_total=len(answer.quotes),
        quotes_verified=sum(verified),
        answer_matches_quotes=None if refused else (bool(answer.quotes) and all(verified)),
        fact_in_answer=fact_in_answer,
        fabricated=fabricated,
        prompt_tokens=answer.prompt_tokens,
        completion_tokens=answer.completion_tokens,
        gate_verdict=answer.gate_verdict,
        gate_raw=answer.gate_raw,
        refusal_source=refusal_source,
        quotes=[asdict(quote) | {"verified": ok} for quote, ok in zip(answer.quotes, verified)],
    )


def refusal_origin(refused: bool, gate_verdict: str) -> str:
    """Кто отказал: гейт (verdict=no), модель (отказ после гейта «да» или без гейта) или никто."""
    if not refused:
        return "none"
    if gate_verdict == "no":
        return "gate"
    if gate_verdict == "bad_format":
        return "gate_bad_format"
    return "model"


def summarize(rows: list[Row]) -> dict[str, Any]:
    main = [row for row in rows if row.kind == "question" and not row.error]
    traps = [row for row in rows if row.kind == "trap" and not row.error]
    quotes_total = sum(row.quotes_total for row in main)
    quotes_verified = sum(row.quotes_verified for row in main)
    return {
        "questions": len(main),
        "with_sources": sum(row.has_sources for row in main),
        "with_quotes": sum(row.has_quotes for row in main),
        "fact_correct": sum(bool(row.fact_in_answer) for row in main),
        "quotes_total": quotes_total,
        "quotes_verified": quotes_verified,
        "quotes_unverified_share": round(1 - quotes_verified / quotes_total, 3) if quotes_total else None,
        "traps": len(traps),
        "traps_refused": sum(row.refused for row in traps),
        "traps_fabricated": sum(bool(row.fabricated) for row in traps),
        "gate_verdicts": verdict_counts(rows),
        "refusal_sources": refusal_counts(rows),
        "tokens": sum(row.prompt_tokens + row.completion_tokens for row in rows),
    }


def verdict_counts(rows: list[Row]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        if not row.error:
            counts[row.gate_verdict] = counts.get(row.gate_verdict, 0) + 1
    return counts


def refusal_counts(rows: list[Row]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        if not row.error and row.refused:
            counts[row.refusal_source] = counts.get(row.refusal_source, 0) + 1
    return counts


def print_summary(summary: dict[str, Any]) -> None:
    for key, value in summary.items():
        print(f"{key:>24}: {value}")


def save_results(rows: list[Row], summary: dict[str, Any], model: str, relevance_gate: bool) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    tag = "_gate" if relevance_gate else ""
    path = RESULTS_DIR / f"w5t4_{model}{tag}_{stamp}.json"
    payload = {"model": model, "strategy": STRATEGY, "config": CONFIG_NAME, "relevance_gate": relevance_gate, "summary": summary,
               "rows": [asdict(row) for row in rows]}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def find_env_file(start: Path) -> Path:
    for directory in (start, *start.parents):
        candidate = directory / ".env"
        if candidate.is_file():
            return candidate
    raise AppError(f"Файл .env не найден ни в {start}, ни в его родительских папках.")


def load_env_file(path: Path) -> None:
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


def parse_args(argv: list[str]) -> dict[str, Any]:
    options: dict[str, Any] = {"limit": None, "model": None, "no_llm": False, "gate": False}
    index = 0
    while index < len(argv):
        name, sep, value = argv[index].partition("=")
        if name in ("--no-llm", "--gate"):
            options["no_llm" if name == "--no-llm" else "gate"] = True
            index += 1
            continue
        if name not in ("--limit", "--model"):
            raise AppError(f"Неизвестный аргумент {name}. Доступны: --limit, --model, --no-llm, --gate.")
        if not sep:
            index += 1
            if index >= len(argv):
                raise AppError(f"Аргумент {name} требует значение.")
            value = argv[index]
        if name == "--limit":
            options["limit"] = int(value)
        else:
            options["model"] = value
        index += 1
    return options


def run(limit: int | None, model: str, use_llm: bool, relevance_gate: bool) -> list[Row]:
    questions = load_questions(QUESTIONS_FILE)[:limit]
    traps = load_questions(TRAPS_FILE)[:limit]
    chunks = load_chunks(STRATEGY)
    bm25 = Bm25Index(chunks)
    ollama = OllamaClient()
    client: GigaChatClient | None = None
    token: str | None = None
    if use_llm:
        client = GigaChatClient(
            credentials=_credentials(),
            scope=os.environ.get("GIGACHAT_SCOPE", "").strip() or DEFAULT_SCOPE,
            ca_cert_files=default_ca_cert_files(),
            token_cache_file=TOKEN_CACHE_FILE,
        )
        token = client.get_access_token()
    rows: list[Row] = []
    for kind, group in (("question", questions), ("trap", traps)):
        for question in group:
            row = run_row(kind, question, chunks, bm25, ollama, client, token, model, relevance_gate)
            rows.append(row)
            print(f"[{kind} {question.id:>3}] ответ: {'отказ' if row.refused else 'есть'}  "
                  f"цитат: {row.quotes_total}/{row.quotes_verified}  "
                  f"{'ОШИБКА: ' + row.error if row.error else ''}")
    return rows


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        options = parse_args(sys.argv[1:] if argv is None else argv)
        model = options["model"] or os.environ.get("GIGACHAT_MODEL", "").strip() or DEFAULT_MODEL
        rows = run(options["limit"], model, use_llm=not options["no_llm"], relevance_gate=options["gate"])
        summary = summarize(rows)
        print()
        print_summary(summary)
        path = save_results(rows, summary, model, options["gate"])
        print(f"\nРезультаты: {path.relative_to(PROJECT_DIR)}")
        return 0
    except (AppError, RetrievalError, GigaChatError, OllamaError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
