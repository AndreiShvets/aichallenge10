"""Локальный RAG: прогон 10 вопросов и 5 ловушек с уровнями контекста и строгой схемой.

Запуск:
  python3 main.py rag                                     # Ollama, qwen2.5:7b, полный контекст, без гейта
  python3 main.py rag --model llama3.2:3b --context full,1000,500
  python3 main.py rag --provider gigachat --gate          # облачный прогон на том же коде
  python3 main.py rag --provider gigachat --model GigaChat-2-Max   # старшая модель GigaChat
  python3 main.py rag --provider veai                     # облако Veai, по умолчанию OpenAI/gpt-6.1-terra
  python3 main.py rag --count 2                           # короткая проверка: 2 вопроса и 2 ловушки
  python3 main.py rag compare results/a.json results/b.json

Для каждого примера фиксируется: уместился ли промпт в окно, соблюдён ли формат (ответ,
источники, дословные цитаты), сколько понадобилось перезапросов, время и токены.
Результаты дописываются после каждого примера: долгий прогон не теряется при сбое.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import os
import re
import statistics
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from gigachat_client import DEFAULT_SCOPE, GigaChatClient, GigaChatError, TOKEN_CACHE_FILE, default_ca_cert_files
from judge import is_answer_correct
from llm import Backend, LlmError
from ollama_client import OllamaClient, OllamaError
from veai_client import VeaiClient, VeaiError
from rag import DONT_KNOW_REPLY, DEFAULT_RETRIES, Fitted, RagAnswer, RagError, ask, fit_context
from relevance import RELEVANCE_VARIANT, is_relevant
from retrieval import Bm25Index, Chunk, RetrievalError, apply_threshold, load_chunks, reciprocal_rank_fusion, vector_ranking

PROJECT_DIR = Path(__file__).resolve().parent
QUESTIONS_FILE = PROJECT_DIR / "questions.json"
TRAPS_FILE = PROJECT_DIR / "traps.json"
DEFAULT_RESULTS_DIR = PROJECT_DIR / "results"
STRATEGY = "structure"
# Конфигурация поиска та же, что в w5t3–w5t4: порог зафиксирован заранее, по нижней границе фактов.
COSINE_THRESHOLD = 0.74
POOL = 10
FINAL_K = 5
QUERY_PREFIX = "search_query: "
DEFAULT_OLLAMA_MODEL = "qwen2.5:7b"
DEFAULT_GIGACHAT_MODEL = "GigaChat"
DEFAULT_VEAI_MODEL = "OpenAI/gpt-6.1-terra"
DEFAULT_NUM_CTX = 4096
DEFAULT_MAX_TOKENS = 700
GIGACHAT_CREDENTIALS_ENV = "GIGACHAT_CREDENTIALS"
VEAI_CREDENTIALS_ENV = "VEAI_CREDENTIALS"
PROVIDERS = ("ollama", "gigachat", "veai")
CONTEXT_LEVELS = ("full", "1000", "500")
KINDS = ("all", "questions", "traps")
# Тип вопроса зафиксирован до прогона по формулировке, а не по результату.
QUESTION_TYPES = {1: "одиночный", 2: "одиночный", 3: "одиночный", 4: "одиночный", 5: "составной",
                  6: "одиночный", 7: "составной", 8: "объяснение", 9: "одиночный", 10: "составной"}

OPTION_HELP = (
    ("--provider NAME", "ollama (локальная модель), gigachat или veai (облако)"),
    ("--model NAME", "модель выбранного провайдера; по умолчанию qwen2.5:7b, GigaChat или OpenAI/gpt-6.1-terra"),
    ("--context LIST", f"уровни контекста через запятую: {', '.join(CONTEXT_LEVELS)} (число — бюджет токенов)"),
    ("--gate", "с проверкой релевантности перед ответом"),
    ("--count N", "первые N вопросов и первые N ловушек"),
    ("--only KIND", "questions, traps или all"),
    ("--retries N", f"сколько раз перезапрашивать ответ при ошибке формата (по умолчанию {DEFAULT_RETRIES})"),
    ("--num-ctx N", f"окно контекста локальной модели в токенах (по умолчанию {DEFAULT_NUM_CTX})"),
    ("--max-tokens N", f"лимит ответа в токенах (по умолчанию {DEFAULT_MAX_TOKENS})"),
    ("--ollama-url URL", "адрес сервера Ollama"),
    ("--env PATH", "файл с ключом облака (GIGACHAT_CREDENTIALS или VEAI_CREDENTIALS) вместо поиска .env вверх по дереву"),
    ("--out DIR", "каталог результатов (по умолчанию results/)"),
)


class AppError(RuntimeError):
    """Ошибка сценария: неверные аргументы, нет ключа, нет индекса или файла с вопросами."""


@dataclass(frozen=True)
class Question:
    id: int
    kind: str  # "question" или "trap"
    question: str
    source: str | None
    expected: list[list[str]]

    @property
    def qtype(self) -> str:
        return QUESTION_TYPES.get(self.id, "—") if self.kind == "question" else "—"


@dataclass(frozen=True)
class Options:
    provider: str
    model: str
    contexts: tuple[str, ...]
    gate: bool
    count: int | None
    only: str
    retries: int
    num_ctx: int
    max_tokens: int
    ollama_url: str
    env_path: Path | None
    out_dir: Path


@dataclass
class Row:
    kind: str
    question_id: int
    qtype: str
    question: str
    context_level: str
    answer: str
    refused: bool
    has_sources: bool
    has_quotes: bool
    quotes_total: int
    quotes_verified: int
    answer_matches_quotes: bool | None
    fact_in_answer: bool | None
    fabricated: bool | None
    valid: bool
    format_ok_first_try: bool
    format_failed: bool
    retries: int
    attempts: int
    errors: list[str] = field(default_factory=list)
    attempt_log: list[dict[str, Any]] = field(default_factory=list)
    quotes: list[dict[str, Any]] = field(default_factory=list)
    gate_verdict: str = "off"
    gate_raw: str = ""
    gate_seconds: float = 0.0
    gate_prompt_tokens: int = 0
    gate_completion_tokens: int = 0
    prompt_tokens: int = 0
    uncached_prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_prompt_tokens: int = 0
    seconds: float = 0.0
    first_attempt_seconds: float = 0.0
    prompt_seconds: float = 0.0
    prompt_chars: int = 0
    prompt_tokens_est: int = 0
    context_tokens: int = 0
    window: int = 0
    window_share: float = 0.0
    truncated: bool = False
    chunks_used: int = 0
    chunks_cut: int = 0
    source_in_retrieval: bool | None = None
    source_kept: bool | None = None
    error: str = ""

    @property
    def tokens(self) -> int:
        """Расход: вход, обработанный заново (кэш префикса не в счёт), выход и запросы гейта."""
        return (self.uncached_prompt_tokens + self.completion_tokens
                + self.gate_prompt_tokens + self.gate_completion_tokens)


def parse_args(argv: list[str]) -> Options:
    provider = "ollama"
    model = ""
    contexts: list[str] = ["full"]
    gate = False
    count: int | None = None
    only = "all"
    retries = DEFAULT_RETRIES
    num_ctx = DEFAULT_NUM_CTX
    max_tokens = DEFAULT_MAX_TOKENS
    ollama_url = ""
    env_path: Path | None = None
    out_dir = DEFAULT_RESULTS_DIR
    for flag, value in _pairs(argv):
        name, given = flag, value is not None
        text = value or ""
        if name == "--provider" and given:
            provider = text.lower()
        elif name == "--model" and given:
            model = text
        elif name == "--context" and given:
            contexts = [item.strip() for item in text.split(",") if item.strip()]
        elif name == "--gate" and not given:
            gate = True
        elif name in ("--count", "--retries", "--num-ctx", "--max-tokens", "--only", "--ollama-url",
                      "--env", "--out") and given:
            if name == "--count":
                count = _positive_int(name, text)
            elif name == "--retries":
                retries = _non_negative_int(name, text)
            elif name == "--num-ctx":
                num_ctx = _positive_int(name, text)
            elif name == "--max-tokens":
                max_tokens = _positive_int(name, text)
            elif name == "--only":
                only = text.lower()
            elif name == "--ollama-url":
                ollama_url = text
            elif name == "--env":
                env_path = Path(text).expanduser()
            else:
                out_dir = Path(text).expanduser()
        else:
            raise AppError(f"Неизвестный аргумент или не хватает значения: {flag}. Доступные: "
                           + ", ".join(item[0] for item in OPTION_HELP))
    if provider not in PROVIDERS:
        raise AppError(f"Провайдер должен быть одним из: {', '.join(PROVIDERS)}.")
    if not model:
        model = {"ollama": DEFAULT_OLLAMA_MODEL, "gigachat": DEFAULT_GIGACHAT_MODEL,
                 "veai": DEFAULT_VEAI_MODEL}[provider]
    for level in contexts:
        if level != "full" and not level.isdecimal():
            raise AppError(f"Уровень контекста «{level}» не понятен: full или число токенов.")
    if only not in KINDS:
        raise AppError(f"--only должно быть одним из: {', '.join(KINDS)}.")
    if provider != "ollama" and len(contexts) > 1:
        print("Предупреждение: уровни контекста у облака не ограничены окном Ollama; "
              "они лишь обрезают чанки перед отправкой.", file=sys.stderr)
    return Options(provider, model, tuple(contexts), gate, count, only, retries, num_ctx, max_tokens,
                   ollama_url, env_path, out_dir)


def _pairs(argv: list[str]) -> list[tuple[str, str | None]]:
    """--flag value и --flag=value → (флаг, значение); флаг без значения → (флаг, None)."""
    pairs: list[tuple[str, str | None]] = []
    args = list(argv)
    while args:
        arg = args.pop(0)
        if not arg.startswith("--"):
            raise AppError(f"Неизвестный аргумент: {arg}. Доступные: " + ", ".join(item[0] for item in OPTION_HELP))
        if "=" in arg:
            pairs.append(tuple(arg.split("=", 1)))
        elif args and not args[0].startswith("--"):
            pairs.append((arg, args.pop(0)))
        else:
            pairs.append((arg, None))
    return pairs


def _positive_int(flag: str, value: str) -> int:
    number = _non_negative_int(flag, value)
    if number < 1:
        raise AppError(f"После {flag} должно быть положительное число.")
    return number


def _non_negative_int(flag: str, value: str) -> int:
    if not value.isascii() or not value.isdecimal():
        raise AppError(f"После {flag} должно быть целое число, получено «{value}».")
    return int(value)


def load_questions(path: Path, kind: str) -> list[Question]:
    if not path.is_file():
        raise AppError(f"Нет файла: {path}")
    items = json.loads(path.read_text(encoding="utf-8"))
    return [Question(int(item["id"]), kind, item["question"], item.get("source"),
                     [[str(variant) for variant in group] for group in item.get("expected", [])])
            for item in items]


def find_env_file(start: Path) -> Path | None:
    for directory in (start, *start.parents):
        candidate = directory / ".env"
        if candidate.is_file():
            return candidate
    return None


def load_env_file(path: Path) -> None:
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        os.environ.setdefault(key, value.strip().strip("'\""))


def retrieve(question: str, chunks: list[Chunk], bm25: Bm25Index, ollama: OllamaClient) -> list[Chunk]:
    """Вектор + BM25, слияние RRF, порог по косинусу до слияния — как в w5t4."""
    vector = ollama.embed([QUERY_PREFIX + question])[0]
    vector_hits = apply_threshold(vector_ranking(chunks, vector)[:POOL], COSINE_THRESHOLD)
    return [hit.chunk for hit in reciprocal_rank_fusion([vector_hits, bm25.ranking(question)[:POOL]], top=FINAL_K)]


def make_backend(options: Options, ollama: OllamaClient | None,
                 gigachat: GigaChatClient | None, veai: VeaiClient | None, token: str) -> Backend:
    # Окно контекста есть только у локальной модели: у облака его подставляет сервис.
    num_ctx = options.num_ctx if options.provider == "ollama" else 0
    return Backend(options.provider, options.model, ollama, gigachat, veai, token, num_ctx, options.max_tokens)


def run_example(question: Question, hits: list[Chunk], backend: Backend, level: str,
                retries: int, gate: bool) -> tuple[RagAnswer, list[Fitted], dict[str, Any]]:
    """Поиск уже сделан; здесь — гейт, ответ с перезапросами и учёт контекста."""
    budget = None if level == "full" else int(level)
    fitted = fit_context(hits, budget)
    extra: dict[str, Any] = {"gate_verdict": "off", "gate_raw": "", "gate_seconds": 0.0,
                             "gate_prompt_tokens": 0, "gate_completion_tokens": 0}
    if gate:
        verdict, raw, result = is_relevant(backend, RELEVANCE_VARIANT, question.question, hits)
        extra = {"gate_verdict": {True: "yes", False: "no", None: "bad_format"}[verdict],
                 "gate_raw": raw, "gate_seconds": result.seconds,
                 "gate_prompt_tokens": result.prompt_tokens, "gate_completion_tokens": result.completion_tokens}
        if verdict is not True:
            # Гейт отсёк: ответ не генерируем, отказ не требует проверки формата.
            answer = RagAnswer(DONT_KNOW_REPLY, False, True, [], True, False, 0, 0, [], [], 0, 0, 0, 0.0, 0.0, 0.0,
                               len(question.question), 0, 0, False)
            return answer, fitted, extra
    answer = ask(backend, question.question, fitted, retries)
    return answer, fitted, extra


def score_row(question: Question, answer: RagAnswer, fitted: list[Fitted], hits: list[Chunk],
              gate: dict[str, Any], level: str, window: int) -> Row:
    verified = sum(quote.verified for quote in answer.quotes)
    has_sources = bool(answer.quotes) and all(quote.source and quote.chunk_id for quote in answer.quotes)
    fact = is_answer_correct(answer.text, question.expected) if question.expected and not answer.refused else False
    first_try = bool(answer.attempt_log) and not answer.attempt_log[0]["errors"]
    return Row(
        kind=question.kind, question_id=question.id, qtype=question.qtype, question=question.question,
        context_level=level, answer=answer.text, refused=answer.refused,
        has_sources=has_sources, has_quotes=bool(answer.quotes), quotes_total=len(answer.quotes),
        quotes_verified=verified,
        answer_matches_quotes=None if answer.refused else (bool(answer.quotes) and verified == len(answer.quotes)),
        fact_in_answer=fact if question.expected else None,
        # Сочинённый ответ — тот, что выдан пользователю; провал формата ответа не выдаёт.
        fabricated=((not answer.refused) and answer.valid) if question.kind == "trap" else None,
        valid=answer.valid, format_ok_first_try=first_try, format_failed=answer.format_failed,
        retries=answer.retries, attempts=answer.attempts, errors=answer.errors, attempt_log=answer.attempt_log,
        quotes=[asdict(quote) for quote in answer.quotes],
        gate_verdict=gate["gate_verdict"], gate_raw=gate["gate_raw"], gate_seconds=gate["gate_seconds"],
        gate_prompt_tokens=gate["gate_prompt_tokens"], gate_completion_tokens=gate["gate_completion_tokens"],
        prompt_tokens=answer.prompt_tokens, uncached_prompt_tokens=answer.uncached_prompt_tokens,
        completion_tokens=answer.completion_tokens,
        cached_prompt_tokens=answer.cached_prompt_tokens, seconds=answer.seconds + gate["gate_seconds"],
        first_attempt_seconds=answer.first_attempt_seconds, prompt_seconds=answer.prompt_seconds,
        prompt_chars=answer.prompt_chars, prompt_tokens_est=answer.prompt_tokens_est,
        context_tokens=answer.context_tokens, window=window,
        window_share=round((answer.context_tokens + answer.completion_tokens / max(answer.attempts, 1)) / window, 3) if window else 0.0,
        truncated=answer.truncated, chunks_used=len(fitted), chunks_cut=sum(1 for item in fitted if item.cut),
        source_in_retrieval=(question.source in {chunk.source for chunk in hits}) if question.source else None,
        source_kept=(question.source in {item.chunk.source for item in fitted}) if question.source else None,
    )


def error_row(question: Question, hits: list[Chunk], level: str, window: int, error: str) -> Row:
    row = Row(question.kind, question.id, question.qtype, question.question, level, "", False, False, False, 0, 0,
              None, None, None, False, False, True, 0, 0, window=window,
              source_in_retrieval=(question.source in {chunk.source for chunk in hits}) if question.source else None)
    row.error = error
    return row


def summarize(rows: list[Row]) -> dict[str, Any]:
    """Сводка прогона. Её же печатает compare: таблица и файлы считаются одной функцией."""
    done = [row for row in rows if not row.error]
    questions = [row for row in done if row.kind == "question"]
    traps = [row for row in done if row.kind == "trap"]
    # Ответ генерировался только там, где его не отсёк гейт: доля формата честна относительно них.
    generated = [row for row in done if row.attempts > 0]
    quotes_total = sum(row.quotes_total for row in questions)
    quotes_verified = sum(row.quotes_verified for row in questions)
    by_type: dict[str, dict[str, int]] = {}
    for row in questions:
        cell = by_type.setdefault(row.qtype, {"correct": 0, "total": 0})
        cell["total"] += 1
        cell["correct"] += int(bool(row.fact_in_answer))

    def median(values: list[float]) -> float | None:
        return round(statistics.median(values), 1) if values else None

    return {
        "questions": len(questions),
        "fact_correct": sum(bool(row.fact_in_answer) for row in questions),
        "fact_correct_with_verified_quote": sum(bool(row.fact_in_answer) and row.quotes_verified > 0 for row in questions),
        "fact_correct_by_type": by_type,
        "with_sources": sum(row.has_sources for row in questions),
        "with_quotes": sum(row.has_quotes for row in questions),
        "quotes_total": quotes_total,
        "quotes_verified": quotes_verified,
        "quotes_unverified_share": round(1 - quotes_verified / quotes_total, 3) if quotes_total else None,
        "answers_generated": len(generated),
        "format_ok_first_try": sum(row.format_ok_first_try for row in done),
        "retried_answers": sum(row.retries > 0 for row in done),
        "retries_total": sum(row.retries for row in done),
        "attempts_total": sum(row.attempts for row in done),
        "format_failed": sum(row.format_failed for row in done),
        "traps": len(traps),
        "traps_refused": sum(row.refused for row in traps),
        # Сочинённый ответ — тот, что действительно выдан. Провал формата отдельно: там ответа нет.
        "traps_fabricated": sum(not row.refused and row.valid for row in traps),
        "traps_format_failed": sum(not row.refused and not row.valid for row in traps),
        "seconds_total": round(sum(row.seconds for row in done), 1),
        "seconds_median": median([row.seconds for row in done]),
        "seconds_median_questions": median([row.seconds for row in questions]),
        "first_attempt_median": median([row.first_attempt_seconds for row in generated]),
        "prompt_seconds_total": round(sum(row.prompt_seconds for row in done), 1),
        "max_prompt_tokens": max((row.context_tokens for row in done), default=0),
        "prompt_tokens_full": sum(row.prompt_tokens for row in done),
        "prompt_tokens_uncached": sum(row.uncached_prompt_tokens for row in done),
        "max_window_share": max((row.window_share for row in done), default=0.0),
        "truncated_context": sum(row.truncated for row in done),
        "tokens": sum(row.tokens for row in done),
        "errors": len(rows) - len(done),
    }


def load_rows(data: dict[str, Any]) -> list[Row]:
    """Строки сохранённого прогона обратно в Row: сводка пересчитывается, а не берётся из файла."""
    names = {item.name for item in dataclasses.fields(Row)}
    return [Row(**{key: value for key, value in row.items() if key in names}) for row in data["rows"]]


def progress(row: Row) -> str:
    if row.error:
        return f"[{row.kind[:1]} {row.question_id}] ОШИБКА: {row.error[:120]}"
    if row.kind == "trap":
        outcome = "отказ" if row.refused else "СОЧИНЕНО"
    elif row.fact_in_answer:
        outcome = "верно"
    else:
        outcome = "неверно" if not row.refused else "отказ"
    return (f"[{row.kind[:1]} {row.question_id}] {outcome} | цитаты {row.quotes_verified}/{row.quotes_total} | "
            f"формат {'ок' if row.valid else 'ПРОВАЛ'} | ретраев {row.retries} | контекст {row.context_tokens} ток. | "
            f"{row.seconds:.1f} с")


def save(rows: list[Row], summary: dict[str, Any] | None, options: Options, level: str, path: Path) -> None:
    payload = {
        "provider": options.provider, "model": options.model, "context_level": level,
        "gate": options.gate, "retries": options.retries, "num_ctx": options.num_ctx,
        "max_tokens": options.max_tokens, "strategy": STRATEGY, "summary": summary,
        "rows": [asdict(row) for row in rows],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def save_csv(rows: list[Row], path: Path) -> None:
    columns = ["kind", "question_id", "qtype", "context_level", "fact_in_answer", "refused", "fabricated",
               "valid", "format_ok_first_try", "format_failed", "retries", "attempts", "has_sources",
               "quotes_total", "quotes_verified", "gate_verdict", "context_tokens", "window", "truncated",
               "chunks_used", "chunks_cut", "seconds", "first_attempt_seconds", "prompt_seconds", "tokens",
               "uncached_prompt_tokens", "error", "question", "answer"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, delimiter=";")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_csv_cell(getattr(row, name)) for name in columns])


def _csv_cell(value: Any) -> Any:
    return json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value


def result_path(options: Options, level: str, out_dir: Path, extension: str) -> Path:
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    model = re.sub(r"[/:\\]", "_", options.model)
    name = f"w6t3_{options.provider}_{model}_{level}{'_gate' if options.gate else ''}_{stamp}.{extension}"
    return out_dir / name


def run_level(options: Options, level: str, examples: list[Question], backend: Backend,
              hits_by_id: dict[int, list[Chunk]], out_dir: Path) -> tuple[list[Row], dict[str, Any], Path]:
    rows: list[Row] = []
    path = result_path(options, level, out_dir, "json")
    print(f"\n=== {options.provider} / {options.model} / контекст {level}{' / гейт' if options.gate else ''} ===",
          flush=True)
    try:
        for question in examples:
            hits = hits_by_id[question.id]
            try:
                answer, fitted, gate = run_example(question, hits, backend, level, options.retries, options.gate)
                row = score_row(question, answer, fitted, hits, gate, level, backend.num_ctx)
            except (LlmError, RagError, GigaChatError, VeaiError, OllamaError) as exc:
                row = error_row(question, hits, level, backend.num_ctx, str(exc))
            rows.append(row)
            print(progress(row), flush=True)
            save(rows, None, options, level, path)
    except KeyboardInterrupt:
        print("\nПрервано: сохранено то, что успело выполниться.", file=sys.stderr, flush=True)
    summary = summarize(rows)
    save(rows, summary, options, level, path)
    csv_path = path.with_suffix(".csv")
    save_csv(rows, csv_path)
    print_summary(summary)
    print(f"Результаты: {path.name}, {csv_path.name}", flush=True)
    return rows, summary, path


def print_summary(summary: dict[str, Any]) -> None:
    for key, value in summary.items():
        print(f"{key:>30}: {value}", flush=True)


def compare(paths: list[Path], print_table: Callable[[list[str], list[list[str]]], None]) -> None:
    """Сводная таблица по сохранённым прогонам.

    Считается из строк, а не из сводки в файле: так таблица не зависит от того,
    какой версией сводки файл был записан.
    """
    if not paths:
        raise AppError("Укажите файлы прогонов: main.py rag compare results/a.json results/b.json")
    headers = ["модель", "контекст", "гейт", "верных", "с цитатой", "источники", "цитаты дословно",
               "ловушки: отказ", "сочинено", "ретраи: ответов / всего", "формат: сразу / провал",
               "вопрос, медиана с", "всего, с", "промпт, ток. (% окна)", "расход, ток."]
    table: list[list[str]] = []
    for path in paths:
        if not path.is_file():
            raise AppError(f"Нет файла: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        if not data.get("rows"):
            raise AppError(f"В {path.name} нет строк: прогон не начат.")
        summary = summarize(load_rows(data))
        name = data["model"] + (" (частично)" if summary["questions"] < len(QUESTION_TYPES) else "")
        table.append([
            name, data["context_level"], "да" if data.get("gate") else "нет",
            f"{summary['fact_correct']} из {summary['questions']}",
            f"{summary['fact_correct_with_verified_quote']} из {summary['questions']}",
            f"{summary['with_sources']} из {summary['questions']}",
            f"{summary['quotes_verified']} из {summary['quotes_total']}",
            f"{summary['traps_refused']} из {summary['traps']}",
            f"{summary['traps_fabricated']} из {summary['traps']}",
            f"{summary['retried_answers']} / {summary['retries_total']}",
            f"{summary['format_ok_first_try']} из {summary['answers_generated']} / {summary['format_failed']}",
            str(summary["seconds_median_questions"]), str(round(summary["seconds_total"])),
            (f"{summary['max_prompt_tokens']} ({summary['max_window_share']:.0%})" if data["provider"] == "ollama"
             else f"{summary['max_prompt_tokens']} (—)"),
            str(summary["tokens"]),
        ])
    print_table(headers, table)
    print("\n«формат: сразу / провал» — ответов, прошедших проверку с первой попытки, из тех, что генерировались "
          "(гейт мог отсечь), и не спасённых перезапросами.")
    print("«расход» — вход, обработанный заново (кэш префикса не в счёт), плюс выход и запросы гейта.")


@dataclass(frozen=True)
class Clients:
    """Клиенты, нужные выбранному провайдеру. Эмбеддинги локальные при любом из них."""

    ollama: OllamaClient | None = None
    gigachat: GigaChatClient | None = None
    veai: VeaiClient | None = None
    token: str = ""


def build_clients(options: Options) -> Clients:
    """Клиент провайдера и токен; для Ollama — проверка, что модель установлена."""
    if options.provider == "ollama":
        ollama = OllamaClient(options.ollama_url) if options.ollama_url else OllamaClient()
        installed = ollama.list_models()
        if options.model not in installed:
            raise AppError(f"Модели {options.model} нет в Ollama. Установлены: {', '.join(installed)}")
        return Clients(ollama=ollama)
    env_path = options.env_path or find_env_file(PROJECT_DIR)
    if env_path is None:
        raise AppError("Не найден .env с ключом облака. Укажите --env PATH.")
    load_env_file(env_path)
    if options.provider == "veai":
        api_key = os.environ.get(VEAI_CREDENTIALS_ENV)
        if not api_key:
            raise AppError(f"В {env_path} не найден ключ {VEAI_CREDENTIALS_ENV}.")
        return Clients(veai=VeaiClient(api_key=api_key))
    credentials = os.environ.get(GIGACHAT_CREDENTIALS_ENV)
    if not credentials:
        raise AppError(f"В {env_path} не найден ключ {GIGACHAT_CREDENTIALS_ENV}.")
    client = GigaChatClient(credentials=credentials,
                            scope=os.environ.get("GIGACHAT_SCOPE", "").strip() or DEFAULT_SCOPE,
                            ca_cert_files=default_ca_cert_files(), token_cache_file=TOKEN_CACHE_FILE, http_logger=None)
    try:
        token = client.get_access_token(True)
    except GigaChatError as exc:
        raise AppError(f"Ошибка авторизации GigaChat: {exc}") from exc
    return Clients(gigachat=client, token=token)


def main(argv: list[str], print_table: Callable[[list[str], list[list[str]]], None]) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        if argv and argv[0] == "compare":
            compare([Path(item).expanduser() for item in argv[1:]], print_table)
            return 0
        options = parse_args(argv)
        questions = load_questions(QUESTIONS_FILE, "question")
        traps = load_questions(TRAPS_FILE, "trap")
        if options.only != "traps" and options.count is not None:
            questions = questions[:options.count]
        if options.only == "traps":
            questions = []
        if options.only != "questions":
            traps = traps[:options.count] if options.count is not None else traps
        else:
            traps = []
        examples = [*questions, *traps]
        try:
            chunks = load_chunks(STRATEGY)
        except RetrievalError as exc:
            raise AppError(str(exc)) from exc
        bm25 = Bm25Index(chunks)
        clients = build_clients(options)
        # Эмбеддинги нужны любому провайдеру: поиск всегда локальный.
        embedder = clients.ollama or OllamaClient()
        backend = make_backend(options, clients.ollama, clients.gigachat, clients.veai, clients.token)
        options.out_dir.mkdir(parents=True, exist_ok=True)
        print(f"Индекс: {STRATEGY}, {len(chunks)} чанков. Примеров: {len(questions)} вопросов, {len(traps)} ловушек.",
              flush=True)
        # Выдача поиска считается один на пример: уровни контекста и модели получают одни чанки.
        hits_by_id = {question.id: retrieve(question.question, chunks, bm25, embedder) for question in examples}
        for level in options.contexts:
            run_level(options, level, examples, backend, hits_by_id, options.out_dir)
        if clients.ollama is not None:
            clients.ollama.unload(options.model)
        return 0
    except AppError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    except (GigaChatError, VeaiError, OllamaError, RetrievalError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nПрервано.", file=sys.stderr)
        return 130
