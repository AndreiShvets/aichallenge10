"""Сравнение конфигураций поиска: вектор, фильтр, BM25, их сочетание и переформулировка.

Запуск:
  python3 main.py                        # 15 вопросов, оба индекса, 5 конфигураций
  python3 main.py --index structure      # один индекс
  python3 main.py --limit 3              # первые N вопросов
  python3 main.py --no-llm               # только поиск, без вызовов GigaChat (бесплатно)

Для каждого вопроса и конфигурации фиксируется:
  нужный чанк в выдаче — есть ли чанк с ожидаемым фактом в top-K;
  мусорные чанки       — чанки в контексте, которые не содержат факта и не из источника вопроса;
  ответ с RAG          — верен ли по ожидаемым фактам (проверка без второй модели).
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from gigachat_client import DEFAULT_SCOPE, GigaChatClient, GigaChatError, TOKEN_CACHE_FILE, default_ca_cert_files
from judge import is_answer_correct, is_correct
from ollama_client import OllamaClient, OllamaError
from pipeline import CONFIGS, Config, retrieve, rewrite_query
from rag import Hit as RagHit, ask, build_rag_prompt
from retrieval import Bm25Index, Chunk, RetrievalError, load_chunks

PROJECT_DIR = Path(__file__).resolve().parent
QUESTIONS_FILE = PROJECT_DIR / "questions.json"
RESULTS_DIR = PROJECT_DIR / "results"
DEFAULT_MODEL = "GigaChat"
STRATEGIES = ("structure", "fixed")


class AppError(RuntimeError):
    """Ошибка сценария: нет ключа, нет вопросов, неверные аргументы."""


@dataclass(frozen=True)
class Question:
    id: int
    question: str
    source: str
    expected: list[list[str]]
    also: list[str]

    def sources(self) -> set[str]:
        return {self.source, *self.also}


@dataclass
class Row:
    strategy: str
    config: str
    question_id: int
    query_used: str
    fact_found: bool
    fact_rank: int | None
    chunks_total: int
    junk_chunks: int
    rag_ok: bool
    rag_text: str
    prompt_tokens: int
    completion_tokens: int


def load_questions(path: Path = QUESTIONS_FILE) -> list[Question]:
    if not path.is_file():
        raise AppError(f"Нет файла с вопросами: {path}")
    return [
        Question(
            id=item["id"],
            question=item["question"],
            source=item["source"],
            expected=item["expected"],
            also=item.get("also", []),
        )
        for item in json.loads(path.read_text(encoding="utf-8"))
    ]


def is_relevant(chunk: Chunk, question: Question) -> bool:
    """Чанк несёт ответ: из нужного документа и содержит ожидаемый факт."""
    return chunk.source in question.sources() and is_correct(chunk.text, question.expected)


def is_junk(chunk: Chunk, question: Question) -> bool:
    """Мусор — чанк, который не несёт ответа и не из источника вопроса.

    Определение фиксировано заранее (вариант Б): не зависит от порога и не подгоняется.
    Чанк из источника без факта мусором не считается: он хотя бы по теме.
    """
    return chunk.source not in question.sources() and not is_correct(chunk.text, question.expected)


def run_question(
    question: Question,
    config: Config,
    strategy: str,
    chunks: list[Chunk],
    bm25: Bm25Index,
    ollama: OllamaClient,
    client: GigaChatClient | None,
    token: str | None,
    model: str,
) -> Row:
    rewritten = question.question
    if config.rewrite and client is not None and token is not None:
        rewritten = rewrite_query(client, token, model, question.question)
    result = retrieve(config, question.question, rewritten, chunks, bm25, ollama)
    fact_rank = next(
        (rank for rank, hit in enumerate(result.hits, 1) if is_relevant(hit.chunk, question)), None,
    )
    junk = sum(is_junk(hit.chunk, question) for hit in result.hits)
    rag_text, rag_ok, prompt_tokens, completion_tokens = "", False, 0, 0
    if client is not None and token is not None:
        fragments = [
            RagHit(hit.chunk.chunk_id, hit.chunk.source, hit.chunk.section, hit.score, hit.chunk.text)
            for hit in result.hits
        ]
        prompt = build_rag_prompt(question.question, fragments)
        answer = ask(client, token, model, prompt)
        rag_text = answer.text
        rag_ok = is_answer_correct(answer.text, question.expected)
        prompt_tokens, completion_tokens = answer.prompt_tokens, answer.completion_tokens
    return Row(
        strategy=strategy,
        config=config.name,
        question_id=question.id,
        query_used=result.query_used,
        fact_found=fact_rank is not None,
        fact_rank=fact_rank,
        chunks_total=len(result.hits),
        junk_chunks=junk,
        rag_ok=rag_ok,
        rag_text=rag_text,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )


def run(strategies: list[str], limit: int | None, model: str, use_llm: bool) -> list[Row]:
    questions = load_questions()[:limit]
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
    for strategy in strategies:
        chunks = load_chunks(strategy)
        bm25 = Bm25Index(chunks)
        for config in CONFIGS:
            for question in questions:
                row = run_question(question, config, strategy, chunks, bm25, ollama, client, token, model)
                rows.append(row)
                print(f"[{strategy}/{config.name}] {question.id:>2}  "
                      f"факт: {'да' if row.fact_found else 'нет'}  мусор: {row.junk_chunks}  "
                      f"верно: {'да' if row.rag_ok else 'нет'}")
    return rows


def summarize(rows: list[Row]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for strategy in sorted({row.strategy for row in rows}):
        for config in CONFIGS:
            part = [row for row in rows if row.strategy == strategy and row.config == config.name]
            if not part:
                continue
            summary[f"{strategy}/{config.name}"] = {
                "questions": len(part),
                "fact_found": sum(row.fact_found for row in part),
                "junk_total": sum(row.junk_chunks for row in part),
                "chunks_total": sum(row.chunks_total for row in part),
                "rag_correct": sum(row.rag_ok for row in part),
                "tokens": sum(row.prompt_tokens + row.completion_tokens for row in part),
            }
    return summary


def print_summary(summary: dict[str, Any]) -> None:
    headers = ["индекс/конфигурация", "факт в выдаче", "мусор", "чанков", "верных ответов", "токены"]
    rows = [
        [name, f"{item['fact_found']}/{item['questions']}", str(item["junk_total"]),
         str(item["chunks_total"]), f"{item['rag_correct']}/{item['questions']}", str(item["tokens"])]
        for name, item in summary.items()
    ]
    print_table(headers, rows)


def print_table(headers: list[str], rows: list[list[str]]) -> None:
    widths = [max(len(header), *(len(row[i]) for row in rows)) for i, header in enumerate(headers)]
    print(" | ".join(header.ljust(widths[i]) for i, header in enumerate(headers)))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(" | ".join(value.ljust(widths[i]) for i, value in enumerate(row)))


def save_results(rows: list[Row], model: str) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    path = RESULTS_DIR / f"w5t3_{model}_{stamp}.json"
    payload = {"model": model, "summary": summarize(rows), "rows": [asdict(row) for row in rows]}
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
    options: dict[str, Any] = {"strategies": list(STRATEGIES), "limit": None, "model": None, "no_llm": False}
    index = 0
    while index < len(argv):
        arg = argv[index]
        name, sep, value = arg.partition("=")
        if name == "--no-llm":
            options["no_llm"] = True
            index += 1
            continue
        if name not in ("--index", "--limit", "--model"):
            raise AppError(f"Неизвестный аргумент {name}. Доступны: --index, --limit, --model, --no-llm.")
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
        model = options["model"] or os.environ.get("GIGACHAT_MODEL", "").strip() or DEFAULT_MODEL
        rows = run(options["strategies"], options["limit"], model, use_llm=not options["no_llm"])
        print()
        print_summary(summarize(rows))
        path = save_results(rows, model)
        print(f"\nРезультаты: {path.relative_to(PROJECT_DIR)}")
        return 0
    except (AppError, RetrievalError, GigaChatError, OllamaError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
