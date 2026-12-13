"""Стенд оптимизации локальной модели: варианты → 10 контрольных вопросов → качество, RAM, скорость.

Запуск:
  python3 main.py list                         # перечень вариантов без обращения к модели
  python3 main.py                              # все варианты по порядку
  python3 main.py --axis quant                 # одна ось: quant, size, window, template
  python3 main.py --variant q7-q4,q7-q8        # выбранные варианты
  python3 main.py --variant q7-q8 --seed 7     # один проход с указанным seed
  python3 main.py --skip-done                  # продолжить цепочку: готовые прогоны не повторяются
  python3 main.py compare results/a.json results/b.json
  python3 main.py table                        # таблицы по осям из всех прогонов в results/

Вариант — это модель (а значит и квантование), окно контекста, бюджет на чанки и шаблон промпта.
Все варианты получают одну и ту же выдачу поиска, поэтому различаются только моделью и промптом.
Для каждого примера фиксируются верность ответа, дословность цитат, перезапросы, скорость
генерации, время до первого токена и пик RAM. Первый вопрос каждого прогона платит за загрузку
модели: перед прогоном модель выгружается, чтобы холодный старт был измерен у всех одинаково.
Результаты дописываются после каждого примера: долгий прогон не теряется при сбое.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import re
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from judge import is_answer_correct
from llm import Backend, LlmError
from metrics import RamSampler
from ollama_client import OllamaClient, OllamaError
from rag import CHARS_PER_TOKEN, DEFAULT_RETRIES, Fitted, RagAnswer, RagError, ask, fit_context
from retrieval import Bm25Index, Chunk, RetrievalError, apply_threshold, load_chunks, reciprocal_rank_fusion, vector_ranking

PROJECT_DIR = Path(__file__).resolve().parent
QUESTIONS_FILE = PROJECT_DIR / "questions.json"
TRAPS_FILE = PROJECT_DIR / "traps.json"
DEFAULT_RESULTS_DIR = PROJECT_DIR / "results"
STRATEGY = "structure"
# Конфигурация поиска та же, что в w5t3–w6t3: порог зафиксирован заранее, по нижней границе фактов.
COSINE_THRESHOLD = 0.74
POOL = 10
FINAL_K = 5
QUERY_PREFIX = "search_query: "
EMBED_MODEL = "nomic-embed-text:latest"
DEFAULT_MAX_TOKENS = 700
# Ollama отдаёт ненулевой load_duration и для уже загруженной модели — доли миллисекунды на её поиск
# в планировщике. Настоящая загрузка занимает секунды, поэтому порог на два порядка выше.
COLD_LOAD_SECONDS = 0.1
# Базовая конфигурация, от которой отсчитываются оси: окно и бюджет из вывода w6t3.
DEFAULT_NUM_CTX = 4096
DEFAULT_LEVEL = "500"
AXES = ("quant", "size", "window", "template")
COMMANDS = ("list", "compare", "table")
# Тип вопроса зафиксирован до прогона по формулировке, а не по результату.
QUESTION_TYPES = {1: "одиночный", 2: "одиночный", 3: "одиночный", 4: "одиночный", 5: "составной",
                  6: "одиночный", 7: "составной", 8: "объяснение", 9: "одиночный", 10: "составной"}

OPTION_HELP = (
    ("--axis LIST", f"оси через запятую: {', '.join(AXES)}"),
    ("--variant LIST", "ключи вариантов через запятую (перечень — main.py list)"),
    ("--seed N", "один проход с этим seed вместо заложенных в варианте"),
    ("--count N", "первые N вопросов и первые N ловушек"),
    ("--retries N", f"сколько раз перезапрашивать ответ при ошибке формата (по умолчанию {DEFAULT_RETRIES})"),
    ("--max-tokens N", f"лимит ответа в токенах (по умолчанию {DEFAULT_MAX_TOKENS})"),
    ("--ollama-url URL", "адрес сервера Ollama"),
    ("--out DIR", "каталог результатов (по умолчанию results/)"),
    ("--dir DIR", "каталог результатов для table (по умолчанию results/)"),
    ("--skip-done", "не повторять прогоны, для которых в --out уже есть полный результат"),
)


class AppError(RuntimeError):
    """Ошибка сценария: неверные аргументы, нет модели, нет индекса или файла с вопросами."""


@dataclass(frozen=True)
class Variant:
    """Одна конфигурация: модель, окно, бюджет на чанки, шаблон."""

    key: str
    label: str
    axes: tuple[str, ...]
    model: str
    num_ctx: int = DEFAULT_NUM_CTX
    level: str = DEFAULT_LEVEL
    template: str = "base"
    traps: bool = False
    think: bool | None = None
    seeds: tuple[int, ...] = (42,)


Q7 = "qwen2.5:7b"
L3 = "llama3.2:3b"
C14 = "qwen2.5-coder:14b"
TWO_PASSES = (42, 7)
TEMPLATE_MODELS = (("q7", Q7, "qwen2.5:7b"), ("l3", L3, "llama3.2:3b"))

VARIANTS: tuple[Variant, ...] = (
    # Квантования одной модели — кривая «качество против размера». Два прохода с разными seed
    # отделяют эффект квантования от разброса между прогонами: разница в один ответ может быть шумом.
    Variant("l3-q4", "llama3.2:3b Q4_K_M", ("quant", "size"), L3, seeds=TWO_PASSES),
    Variant("l3-q8", "llama3.2:3b Q8_0", ("quant",), f"{L3}-instruct-q8_0", seeds=TWO_PASSES),
    Variant("q7-q2", "qwen2.5:7b Q2_K", ("quant",), f"{Q7}-instruct-q2_K", seeds=TWO_PASSES),
    Variant("q7-q3", "qwen2.5:7b Q3_K_M", ("quant",), f"{Q7}-instruct-q3_K_M", seeds=TWO_PASSES),
    Variant("q7-q4", "qwen2.5:7b Q4_K_M", ("quant", "size"), Q7, seeds=TWO_PASSES),
    Variant("q7-q8", "qwen2.5:7b Q8_0", ("quant",), f"{Q7}-instruct-q8_0", seeds=TWO_PASSES),
    Variant("c14-q2", "qwen2.5-coder:14b Q2_K", ("quant",), f"{C14}-instruct-q2_K"),
    Variant("c14-q3", "qwen2.5-coder:14b Q3_K_S", ("quant",), f"{C14}-instruct-q3_K_S"),
    # Размер модели при одном квантовании Q4_K_M.
    Variant("coder7-q4", "qwen2.5-coder:7b Q4_K_M", ("size",), "qwen2.5-coder:7b"),
    Variant("q3-8b", "qwen3:8b Q4_K_M", ("size",), "qwen3:8b", think=False),
    Variant("c14-q4", "qwen2.5-coder:14b Q4_K_M", ("quant", "size"), C14),
    # Окно контекста на одном и том же полном промпте (около 2200 токенов).
    Variant("win-1024", "qwen2.5:7b, окно 1024, полный контекст", ("window",), Q7, num_ctx=1024, level="full"),
    Variant("win-4096", "qwen2.5:7b, окно 4096, полный контекст", ("window",), Q7, num_ctx=4096, level="full"),
    Variant("win-8192", "qwen2.5:7b, окно 8192, полный контекст", ("window",), Q7, num_ctx=8192, level="full"),
    # То же для выбранного бюджета 500: промпт около 800 токенов — какое окно ему действительно нужно.
    Variant("win-1024-500", "qwen2.5:7b, окно 1024, контекст 500", ("window",), Q7, num_ctx=1024),
    Variant("win-2048-500", "qwen2.5:7b, окно 2048, контекст 500", ("window",), Q7, num_ctx=2048),
    # Промпт-шаблоны — на вопросах и ловушках, на сильной и слабой модели.
    *(Variant(f"{prefix}-{name}", f"{shown}, {name}", ("template",), model, traps=True, template=name)
      for prefix, model, shown in TEMPLATE_MODELS
      for name in ("base", "quote_first", "short", "fewshot")),
)
VARIANT_BY_KEY = {variant.key: variant for variant in VARIANTS}
# Откуда отсчитывается разница верных ответов внутри оси: у квантований — Q4 той же модели,
# у размеров — 7B Q4, у окна — 4096, у шаблонов — базовый шаблон той же модели.
REFERENCE_KEY = {"size": "q7-q4", "window": "win-4096", "template": "-base"}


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
    variants: tuple[Variant, ...]
    seed: int | None
    count: int | None
    retries: int
    max_tokens: int
    ollama_url: str
    out_dir: Path
    dir_path: Path
    files: tuple[Path, ...]
    skip_done: bool = False


@dataclass
class Row:
    kind: str
    question_id: int
    qtype: str
    question: str
    answer: str
    refused: bool
    has_sources: bool
    quotes_total: int
    quotes_verified: int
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
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    first_attempt_seconds: float = 0.0
    first_token_seconds: float = 0.0
    prompt_seconds: float = 0.0
    generation_seconds: float = 0.0
    load_seconds: float = 0.0
    cold: bool = False
    prompt_chars: int = 0
    context_tokens: int = 0
    window: int = 0
    window_share: float = 0.0
    truncated: bool = False
    chunks_used: int = 0
    chunks_cut: int = 0
    source_in_retrieval: bool | None = None
    source_kept: bool | None = None
    ram_gb: float | None = None
    ps_gb: float | None = None
    error: str = ""

    @property
    def tokens_per_s(self) -> float:
        return self.completion_tokens / self.generation_seconds if self.generation_seconds > 0 else 0.0


def parse_args(argv: list[str]) -> Options:
    flags, positional = _pairs(argv)
    # Ключи — имя флага без подстановки значения: сам флаг приходит из командной строки.
    values = {name.split()[0]: [] for name, _ in OPTION_HELP}
    for name, value in flags:
        if name not in values:
            raise AppError(f"Неизвестный аргумент или не хватает значения: {name}. Доступные: "
                           + ", ".join(item[0] for item in OPTION_HELP))
        values[name].append(value or "")
    command = ""
    if positional and positional[0] in COMMANDS:
        command = positional.pop(0)
    def as_path(text: str) -> Path:
        return Path(text).expanduser()

    out_dir = _one(values, "--out", DEFAULT_RESULTS_DIR, as_path)
    dir_path = _one(values, "--dir", out_dir, as_path)
    seed = _one(values, "--seed", None, lambda text: _positive_int("--seed", text))
    count = _one(values, "--count", None, lambda text: _positive_int("--count", text))
    retries = _one(values, "--retries", DEFAULT_RETRIES, lambda text: _non_negative_int("--retries", text))
    max_tokens = _one(values, "--max-tokens", DEFAULT_MAX_TOKENS, lambda text: _positive_int("--max-tokens", text))
    ollama_url = _one(values, "--ollama-url", "")
    if command == "list":
        variants, files = VARIANTS, ()
    elif command == "compare":
        variants, files = (), tuple(Path(item).expanduser() for item in positional)
    elif command == "table":
        variants, files = (), ()
        if positional:
            raise AppError("table читает каталог --dir; файлы перечислять не нужно.")
    else:
        variants = select_variants(_list(values, "--axis"), _list(values, "--variant"))
        files = ()
    if seed is not None and command in COMMANDS:
        raise AppError("--seed относится к прогону, а не к команде " + command)
    return Options(variants, seed, count, retries, max_tokens, ollama_url, out_dir, dir_path, files,
                   bool(values["--skip-done"]))


def _pairs(argv: list[str]) -> tuple[list[tuple[str, str | None]], list[str]]:
    """--flag value и --flag=value → (флаг, значение); флаг без значения → (флаг, None); прочее — позиционное."""
    flags: list[tuple[str, str | None]] = []
    positional: list[str] = []
    args = list(argv)
    while args:
        arg = args.pop(0)
        if not arg.startswith("--"):
            positional.append(arg)
        elif "=" in arg:
            flags.append(tuple(arg.split("=", 1)))
        elif args and not args[0].startswith("--"):
            flags.append((arg, args.pop(0)))
        else:
            flags.append((arg, None))
    return flags, positional


def _one(values: dict[str, list[str]], flag: str, default: Any, convert: Callable[[str], Any] | None = None) -> Any:
    """Значение флага: по умолчанию — default; флаг повторён дважды — ошибка."""
    given = values[flag]
    if not given:
        return default
    if len(given) > 1:
        raise AppError(f"{flag} указан дважды.")
    return convert(given[0]) if convert is not None else given[0]


def _list(values: dict[str, list[str]], flag: str) -> list[str]:
    given = values[flag]
    if len(given) > 1:
        raise AppError(f"{flag} указан дважды: перечислите значения через запятую.")
    return [item.strip() for item in given[0].split(",") if item.strip()] if given else []


def _positive_int(flag: str, value: str) -> int:
    number = _non_negative_int(flag, value)
    if number < 1:
        raise AppError(f"После {flag} должно быть положительное число.")
    return number


def _non_negative_int(flag: str, value: str) -> int:
    if not value.isascii() or not value.isdecimal():
        raise AppError(f"После {flag} должно быть целое число, получено «{value}».")
    return int(value)


def select_variants(axes: list[str], keys: list[str]) -> tuple[Variant, ...]:
    """Варианты по осям или по ключам; без фильтра — все, в порядке VARIANTS."""
    for axis in axes:
        if axis not in AXES:
            raise AppError(f"Ось «{axis}» не известна: {', '.join(AXES)}.")
    for key in keys:
        if key not in VARIANT_BY_KEY:
            raise AppError(f"Вариант «{key}» не известен. Перечень: main.py list")
    if keys:
        chosen = [VARIANT_BY_KEY[key] for key in keys]
        if axes:
            chosen = [variant for variant in chosen if any(axis in variant.axes for axis in axes)]
    else:
        chosen = [variant for variant in VARIANTS if not axes or any(axis in variant.axes for axis in axes)]
    return tuple(chosen)


def load_questions(path: Path, kind: str) -> list[Question]:
    if not path.is_file():
        raise AppError(f"Нет файла: {path}")
    items = json.loads(path.read_text(encoding="utf-8"))
    return [Question(int(item["id"]), kind, item["question"], item.get("source"),
                     [[str(variant) for variant in group] for group in item.get("expected", [])])
            for item in items]


def retrieve(question: str, chunks: list[Chunk], bm25: Bm25Index, ollama: OllamaClient) -> list[Chunk]:
    """Вектор + BM25, слияние RRF, порог по косинусу до слияния — как в w5t4 и w6t3."""
    vector = ollama.embed([QUERY_PREFIX + question])[0]
    vector_hits = apply_threshold(vector_ranking(chunks, vector)[:POOL], COSINE_THRESHOLD)
    return [hit.chunk for hit in reciprocal_rank_fusion([vector_hits, bm25.ranking(question)[:POOL]], top=FINAL_K)]


def make_cold(ollama: OllamaClient, model: str) -> None:
    """Выгружает модель: первый вопрос каждого прогона платит за загрузку, и холодный старт измерим у всех."""
    if model not in ollama.loaded_models():
        return
    ollama.unload(model)
    for _ in range(50):
        if model not in ollama.loaded_models():
            return
        time.sleep(0.2)


def budget_of(level: str) -> int | None:
    return None if level == "full" else int(level)


def score_row(question: Question, answer: RagAnswer, fitted: list[Fitted], hits: list[Chunk],
              window: int) -> Row:
    verified = sum(quote.verified for quote in answer.quotes)
    has_sources = bool(answer.quotes) and all(quote.source and quote.chunk_id for quote in answer.quotes)
    fact = is_answer_correct(answer.text, question.expected) if question.expected and not answer.refused else False
    first_try = bool(answer.attempt_log) and not answer.attempt_log[0]["errors"]
    return Row(
        kind=question.kind, question_id=question.id, qtype=question.qtype, question=question.question,
        answer=answer.text, refused=answer.refused, has_sources=has_sources, quotes_total=len(answer.quotes),
        quotes_verified=verified, fact_in_answer=fact if question.expected else None,
        # Сочинённый ответ — тот, что выдан пользователю; провал формата ответа не выдаёт.
        fabricated=((not answer.refused) and answer.valid) if question.kind == "trap" else None,
        valid=answer.valid, format_ok_first_try=first_try, format_failed=answer.format_failed,
        retries=answer.retries, attempts=answer.attempts, errors=answer.errors, attempt_log=answer.attempt_log,
        quotes=[asdict(quote) for quote in answer.quotes],
        prompt_tokens=answer.prompt_tokens, completion_tokens=answer.completion_tokens, seconds=answer.seconds,
        first_attempt_seconds=answer.first_attempt_seconds, first_token_seconds=answer.first_token_seconds,
        prompt_seconds=answer.prompt_seconds, generation_seconds=answer.generation_seconds,
        load_seconds=answer.load_seconds, cold=answer.load_seconds > COLD_LOAD_SECONDS,
        prompt_chars=answer.prompt_chars, context_tokens=answer.context_tokens, window=window,
        window_share=(round((answer.context_tokens + answer.completion_tokens / max(answer.attempts, 1)) / window, 3)
                      if window else 0.0),
        truncated=answer.truncated, chunks_used=len(fitted), chunks_cut=sum(1 for item in fitted if item.cut),
        source_in_retrieval=(question.source in {chunk.source for chunk in hits}) if question.source else None,
        source_kept=(question.source in {item.chunk.source for item in fitted}) if question.source else None,
    )


def error_row(question: Question, hits: list[Chunk], window: int, error: str) -> Row:
    row = Row(question.kind, question.id, question.qtype, question.question, "", False, False, 0, 0,
              None, None, False, False, True, 0, 0, window=window,
              source_in_retrieval=(question.source in {chunk.source for chunk in hits}) if question.source else None)
    row.error = error
    return row


def summarize(rows: list[Row]) -> dict[str, Any]:
    """Сводка прогона. Её же печатают compare и table: таблицы считаются одной функцией из строк."""
    done = [row for row in rows if not row.error]
    questions = [row for row in done if row.kind == "question"]
    traps = [row for row in done if row.kind == "trap"]
    generated = [row for row in done if row.attempts > 0]
    generation_seconds = sum(row.generation_seconds for row in done)
    by_type: dict[str, dict[str, int]] = {}
    for row in questions:
        cell = by_type.setdefault(row.qtype, {"correct": 0, "total": 0})
        cell["total"] += 1
        cell["correct"] += int(bool(row.fact_in_answer))
    cold = [row for row in done if row.cold]
    # Тёплое время до первого токена — по вопросам: ловушки короче, их включение занизило бы оценку.
    warm = [row for row in questions if not row.cold and row.attempts > 0]

    def ratio(part: float, whole: float) -> float | None:
        return round(part / whole, 1) if whole > 0 else None

    def median(values: list[float]) -> float | None:
        return round(statistics.median(values), 1) if values else None

    # Скорость обработки промпта честна только в первой попытке первого вопроса прогона: модель только
    # загружена, кэша нет, и оценён весь промпт. В остальных запросах начало промпта взято из кэша
    # префикса: Ollama отдаёт длину всего промпта, а время — только новой части, и их отношение
    # завышено в разы. Поэтому сумма по попыткам строки здесь не годится — только журнал попытки.
    first_log = cold[0].attempt_log[0] if cold and cold[0].attempt_log else None
    return {
        "questions": len(questions),
        "fact_correct": sum(bool(row.fact_in_answer) for row in questions),
        "fact_correct_with_verified_quote": sum(bool(row.fact_in_answer) and row.quotes_verified > 0 for row in questions),
        "fact_correct_by_type": by_type,
        "with_sources": sum(row.has_sources for row in questions),
        "quotes_total": sum(row.quotes_total for row in questions),
        "quotes_verified": sum(row.quotes_verified for row in questions),
        "answers_generated": len(generated),
        "format_ok_first_try": sum(row.format_ok_first_try for row in done),
        "retried_answers": sum(row.retries > 0 for row in done),
        "retries_total": sum(row.retries for row in done),
        "format_failed": sum(row.format_failed for row in done),
        "traps": len(traps),
        "traps_refused": sum(row.refused for row in traps),
        "traps_fabricated": sum(not row.refused and row.valid for row in traps),
        "traps_format_failed": sum(not row.refused and not row.valid for row in traps),
        "seconds_total": round(sum(row.seconds for row in done), 1),
        "seconds_median_questions": median([row.seconds for row in questions]),
        # Скорость — сумма токенов, делённая на сумму времени: устойчивее, чем среднее по коротким ответам.
        "tokens_per_s": ratio(sum(row.completion_tokens for row in done), generation_seconds),
        "prompt_tokens_per_s": (ratio(first_log["prompt_tokens"], first_log["prompt_seconds"])
                                if first_log else None),
        "ttft_cold": round(cold[0].first_token_seconds, 1) if cold else None,
        "ttft_warm_median": median([row.first_token_seconds for row in warm]),
        "load_seconds": round(cold[0].load_seconds, 1) if cold else None,
        "ram_gb": max((row.ram_gb for row in done if row.ram_gb is not None), default=None),
        "ps_gb": max((row.ps_gb for row in done if row.ps_gb is not None), default=None),
        "max_prompt_tokens": max((row.context_tokens for row in done), default=0),
        "truncated_context": sum(row.truncated for row in done),
        "prompt_tokens": sum(row.prompt_tokens for row in done),
        "completion_tokens": sum(row.completion_tokens for row in done),
        "errors": len(rows) - len(done),
    }


def load_rows(data: dict[str, Any]) -> list[Row]:
    """Строки сохранённого прогона обратно в Row: сводка пересчитывается, а не берётся из файла."""
    names = {item.name for item in dataclasses.fields(Row)}
    rows = []
    for saved in data["rows"]:
        row = Row(**{key: value for key, value in saved.items() if key in names})
        # Признаки холодного старта и обрезки выводятся из измеренных и оценённых величин, а не берутся из файла.
        row.cold = row.load_seconds > COLD_LOAD_SECONDS
        row.truncated = row.window > 0 and round(row.prompt_chars / CHARS_PER_TOKEN) > row.window
        rows.append(row)
    return rows


def progress(row: Row) -> str:
    if row.error:
        return f"[{row.kind[:1]} {row.question_id}] ОШИБКА: {row.error[:120]}"
    if row.kind == "trap":
        outcome = "отказ" if row.refused else "СОЧИНЕНО"
    elif row.fact_in_answer:
        outcome = "верно"
    else:
        outcome = "неверно" if not row.refused else "отказ"
    cold = f" (загрузка {row.load_seconds:.1f} с)" if row.cold else ""
    return (f"[{row.kind[:1]} {row.question_id}] {outcome} | цитаты {row.quotes_verified}/{row.quotes_total} | "
            f"формат {'ок' if row.valid else 'ПРОВАЛ'} | ретраев {row.retries} | {row.tokens_per_s:.1f} ток/с | "
            f"1-й токен {row.first_token_seconds:.1f} с{cold} | RAM {row.ram_gb} ГБ | {row.seconds:.1f} с")


def result_path(variant: Variant, seed: int, out_dir: Path, extension: str) -> Path:
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    path = out_dir / f"w6t4_{variant.key}_s{seed}_{stamp}.{extension}"
    number = 2
    # Два прогона за одну секунду (например, при отладке на заглушке) не должны затирать друг друга.
    while path.exists():
        path = out_dir / f"w6t4_{variant.key}_s{seed}_{stamp}-{number}.{extension}"
        number += 1
    return path


def save(rows: list[Row], summary: dict[str, Any] | None, header: dict[str, Any], path: Path) -> None:
    payload = {**header, "summary": summary, "rows": [asdict(row) for row in rows]}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def save_csv(rows: list[Row], path: Path) -> None:
    columns = ["kind", "question_id", "qtype", "fact_in_answer", "refused", "fabricated", "valid", "format_failed",
               "retries", "attempts", "quotes_total", "quotes_verified", "cold", "context_tokens", "window",
               "truncated", "first_token_seconds", "load_seconds", "prompt_seconds", "generation_seconds",
               "prompt_tokens", "completion_tokens", "seconds", "ram_gb", "ps_gb", "error", "question", "answer"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, delimiter=";")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_csv_cell(getattr(row, name)) for name in columns])


def _csv_cell(value: Any) -> Any:
    return json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value


def run_variant(variant: Variant, seed: int, examples: list[Question], hits_by_id: dict[int, list[Chunk]],
                ollama: OllamaClient, options: Options) -> tuple[list[Row], dict[str, Any], Path]:
    """Один прогон: все примеры на одной конфигурации, с холодным стартом на первом."""
    backend = Backend(variant.model, ollama, variant.num_ctx, options.max_tokens, seed, variant.think)
    info = ollama.model_info(variant.model)
    make_cold(ollama, variant.model)
    path = result_path(variant, seed, options.out_dir, "json")
    header = {"key": variant.key, "label": variant.label, "axes": list(variant.axes), "model": variant.model,
              "num_ctx": variant.num_ctx, "context_level": variant.level, "template": variant.template,
              "seed": seed, "retries": options.retries, "max_tokens": options.max_tokens, "strategy": STRATEGY,
              **info}
    print(f"\n=== {variant.label} | окно {variant.num_ctx} | контекст {variant.level} | шаблон {variant.template}"
          f" | seed {seed} ===", flush=True)
    print(f"Файл {info['file_gb']} ГБ; квантование {info['quantization']}; параметров {info['parameters']}.",
          flush=True)
    rows: list[Row] = []
    budget = budget_of(variant.level)
    try:
        for question in examples:
            hits = hits_by_id[question.id]
            fitted = fit_context(hits, budget)
            try:
                with RamSampler() as sampler:
                    answer = ask(backend, question.question, fitted, options.retries, variant.template)
                row = score_row(question, answer, fitted, hits, variant.num_ctx)
                # Пик памяти — за весь пример, включая загрузку; /api/ps — сколько держит сама Ollama.
                row.ram_gb = sampler.peak_gb
                row.ps_gb = ollama.memory_gb(variant.model)
            except (LlmError, RagError, OllamaError) as exc:
                row = error_row(question, hits, variant.num_ctx, str(exc))
            rows.append(row)
            print(progress(row), flush=True)
            save(rows, None, header, path)
    except KeyboardInterrupt:
        print("\nПрервано: сохранено то, что успело выполниться.", file=sys.stderr, flush=True)
    summary = summarize(rows)
    save(rows, summary, header, path)
    csv_path = path.with_suffix(".csv")
    save_csv(rows, csv_path)
    print_summary(summary)
    print(f"Результаты: {path.name}, {csv_path.name}", flush=True)
    return rows, summary, path


def print_summary(summary: dict[str, Any]) -> None:
    for key, value in summary.items():
        print(f"{key:>28}: {value}", flush=True)


def _entries(paths: list[Path]) -> list[dict[str, Any]]:
    """Загруженные прогоны: данные файла и сводка, пересчитанная из строк."""
    entries = []
    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise AppError(f"Не удалось прочитать {path}: {exc}") from exc
        if not data.get("rows") or "key" not in data:
            raise AppError(f"В {path.name} нет строк прогона.")
        entries.append({"path": path, "data": data, "summary": summarize(load_rows(data))})
    return entries


def _sort_key(entry: dict[str, Any]) -> tuple[int, int]:
    key = entry["data"]["key"]
    order = list(VARIANT_BY_KEY).index(key) if key in VARIANT_BY_KEY else len(VARIANT_BY_KEY)
    return order, int(entry["data"].get("seed") or 0)


def _cell(value: Any, digits: int = 1, suffix: str = "") -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}{suffix}" if isinstance(value, float) else f"{value}{suffix}"


def _quality(summary: dict[str, Any]) -> list[str]:
    traps = summary["traps"]
    return [
        f"{summary['fact_correct']} из {summary['questions']}",
        str(summary["fact_correct_with_verified_quote"]),
        f"{summary['quotes_verified']} из {summary['quotes_total']}",
        str(summary["retried_answers"]),
        f"{summary['format_ok_first_try']} из {summary['answers_generated']} / {summary['format_failed']}",
        (f"{summary['traps_refused']} / {summary['traps_fabricated']} из {traps}" if traps else "—"),
    ]


def _resources(entry: dict[str, Any]) -> list[str]:
    data, summary = entry["data"], entry["summary"]
    return [
        _cell(data.get("file_gb"), 2),
        _cell(summary["ram_gb"], 2),
        _cell(summary["ps_gb"], 2),
        _cell(summary["tokens_per_s"]),
        _cell(summary["prompt_tokens_per_s"]),
        f"{_cell(summary['ttft_cold'])} / {_cell(summary['ttft_warm_median'])}",
        _cell(summary["seconds_median_questions"]),
        _cell(summary["seconds_total"]),
    ]


QUALITY_HEADERS = ["верных", "с цитатой", "цитаты дословно", "ретраи", "формат: сразу / провал",
                   "ловушки: отказ / сочинено"]
RESOURCE_HEADERS = ["файл, ГБ", "RAM, ГБ", "/api/ps, ГБ", "ток/с", "промпт, ток/с (1-й вопрос)",
                    "1-й токен: холодный / тёплый, с", "вопрос, медиана с", "всего, с"]

# Колонки, по которым варианты внутри оси различаются; остальное общее.
AXIS_HEADERS = {
    "quant": ["вариант", "seed", "Δ верных к Q4", *QUALITY_HEADERS, *RESOURCE_HEADERS],
    "size": ["вариант", "seed", "Δ верных к 7B Q4", *QUALITY_HEADERS, *RESOURCE_HEADERS],
    "window": ["вариант", "окно", "контекст", "обрезки", *QUALITY_HEADERS, *RESOURCE_HEADERS],
    "template": ["модель", "шаблон", "верных", "Δ верных к базовому", *QUALITY_HEADERS[1:], *RESOURCE_HEADERS[1:2],
                 *RESOURCE_HEADERS[3:4], *RESOURCE_HEADERS[5:8]],
}


def reference_key(axis: str, entry: dict[str, Any]) -> str:
    key = entry["data"]["key"]
    if axis == "quant":
        return key.rsplit("-", 1)[0] + "-q4"
    if axis == "template":
        return key.rsplit("-", 1)[0] + "-base"
    return REFERENCE_KEY[axis]


def axis_table(axis: str, entries: list[dict[str, Any]]) -> tuple[list[str], list[list[str]]]:
    """Таблица одной оси. Δ верных — против опорного варианта той же оси и того же seed."""
    table: list[list[str]] = []
    for entry in sorted(entries, key=_sort_key):
        data, summary = entry["data"], entry["summary"]
        reference = next((item for item in entries
                          if item["data"]["key"] == reference_key(axis, entry)
                          and item["data"].get("seed") == data.get("seed")), None)
        difference = (summary['fact_correct'] - reference['summary']['fact_correct']
                     if reference and reference is not entry else None)
        # Ноль без знака: «+0» читается как изменение, хотя его не было.
        delta = "—" if difference is None else (f"{difference:+d}" if difference else "0")
        name = f"{data['label']} (частично)" if summary["questions"] < len(QUESTION_TYPES) else data["label"]
        if axis == "quant":
            table.append([name, str(data.get("seed")), delta, *_quality(summary), *_resources(entry)])
        elif axis == "size":
            table.append([name, str(data.get("seed")), delta, *_quality(summary), *_resources(entry)])
        elif axis == "window":
            table.append([name, str(data["num_ctx"]), str(data["context_level"]), str(summary["truncated_context"]),
                          *_quality(summary), *_resources(entry)])
        else:
            quality = _quality(summary)
            resources = _resources(entry)
            table.append([name.rsplit(", ", 1)[0], data["template"], quality[0], delta, *quality[1:],
                          resources[1], resources[3], resources[5], resources[6], resources[7]])
    return AXIS_HEADERS[axis], table


def compare(paths: list[Path], print_table: Callable[[list[str], list[list[str]]], None]) -> None:
    """Сводная таблица по сохранённым прогонам.

    Считается из строк, а не из сводки в файле: так таблица не зависит от того,
    какой версией сводки файл был записан.
    """
    if not paths:
        raise AppError("Укажите файлы прогонов: main.py compare results/a.json results/b.json")
    headers = ["ось", "вариант", "seed", *QUALITY_HEADERS, *RESOURCE_HEADERS]
    table = []
    for entry in sorted(_entries(paths), key=_sort_key):
        data = entry["data"]
        table.append([", ".join(data.get("axes") or []), data["label"], str(data.get("seed")),
                      *_quality(entry["summary"]), *_resources(entry)])
    print_table(headers, table)
    print("\n«1-й токен» — время до первого куска текста: в первом вопросе прогона (с загрузкой модели) "
          "и медиана остальных вопросов.")
    print("«RAM» — пик RSS процессов runner во время примера; «/api/ps» — сколько памяти держит сама Ollama.")
    print("«промпт, ток/с» — первый вопрос прогона, когда кэша префикса ещё нет: в остальных запросах "
          "Ollama отдаёт длину всего промпта, а время — только части вне кэша.")


def table(dir_path: Path, print_table: Callable[[list[str], list[list[str]]], None]) -> None:
    """Таблицы по осям из всех прогонов каталога."""
    paths = sorted(dir_path.glob("w6t4_*.json"))
    if not paths:
        raise AppError(f"В {dir_path} нет прогонов (w6t4_*.json).")
    entries = _entries(paths)
    for axis in AXES:
        selected = [entry for entry in entries if axis in (entry["data"].get("axes") or [])]
        if not selected:
            continue
        print(f"\n### Ось «{axis}»")
        headers, rows = axis_table(axis, selected)
        print_table(headers, rows)
    print("\nΔ верных — разница верных ответов с опорным вариантом той же оси и того же seed.\n"
          "«1-й токен» — до первого куска текста: в первом вопросе прогона (с загрузкой модели) "
          "и медиана остальных.\n"
          "«промпт, ток/с» — первый вопрос прогона: модель только загружена, кэша префикса нет, "
          "оценён весь промпт.")


def list_variants() -> None:
    headers = ["ключ", "оси", "модель", "окно", "контекст", "шаблон", "ловушки", "seed"]
    rows = [[variant.key, ",".join(variant.axes), variant.model, str(variant.num_ctx), variant.level,
             variant.template, "да" if variant.traps else "нет", ",".join(map(str, variant.seeds))]
            for variant in VARIANTS]
    print_table(headers, rows)
    print(f"\nВсего вариантов: {len(VARIANTS)}, прогонов: {sum(len(variant.seeds) for variant in VARIANTS)}.")


def print_table(headers: list[str], rows: list[list[str]]) -> None:
    """Таблица с выравниванием по ширине колонки — без внешних библиотек."""
    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(str(cell)))
    print("  " + "  ".join(header.ljust(widths[index]) for index, header in enumerate(headers)).rstrip())
    print("  " + "  ".join("-" * width for width in widths))
    for row in rows:
        print("  " + "  ".join(str(cell).ljust(widths[index]) for index, cell in enumerate(row)).rstrip())


def main(argv: list[str]) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        options = parse_args(argv)
        if argv[:1] == ["list"]:
            list_variants()
            return 0
        if argv[:1] == ["compare"]:
            compare(list(options.files), print_table)
            return 0
        if argv[:1] == ["table"]:
            table(options.dir_path, print_table)
            return 0
        return run(options)
    except AppError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    except (OllamaError, RetrievalError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nПрервано.", file=sys.stderr)
        return 130


def finished_runs(out_dir: Path, expected: dict[str, int]) -> set[tuple[str, int]]:
    """Прогоны, для которых в каталоге уже есть полный результат: все примеры, без ошибок связи."""
    done: set[tuple[str, int]] = set()
    for path in out_dir.glob("w6t4_*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        rows = data.get("rows") or []
        key, seed = data.get("key"), int(data.get("seed") or 0)
        if key in expected and len(rows) == expected[key] and not any(row.get("error") for row in rows):
            done.add((key, seed))
    return done


def run(options: Options) -> int:
    questions = load_questions(QUESTIONS_FILE, "question")
    traps = load_questions(TRAPS_FILE, "trap")
    if options.count is not None:
        questions = questions[:options.count]
    traps = traps[:options.count] if options.count is not None else traps
    try:
        chunks = load_chunks(STRATEGY)
    except RetrievalError as exc:
        raise AppError(str(exc)) from exc
    ollama = OllamaClient(options.ollama_url) if options.ollama_url else OllamaClient()
    installed = ollama.list_models()
    for variant in options.variants:
        if variant.model not in installed:
            raise AppError(f"Модели {variant.model} нет в Ollama. Установлены: {', '.join(installed)}")
    options.out_dir.mkdir(parents=True, exist_ok=True)
    runs = [(variant, seed) for variant in options.variants
            for seed in ((options.seed,) if options.seed is not None else variant.seeds)]
    if options.skip_done:
        expected = {variant.key: len(questions) + (len(traps) if variant.traps else 0) for variant, _ in runs}
        finished = finished_runs(options.out_dir, expected)
        skipped = [f"{variant.key}/s{seed}" for variant, seed in runs if (variant.key, seed) in finished]
        runs = [run for run in runs if (run[0].key, run[1]) not in finished]
        if skipped:
            print(f"Пропущено готовых прогонов: {len(skipped)} ({', '.join(skipped)}).", flush=True)
    if not runs:
        print("Все выбранные прогоны уже выполнены.", flush=True)
        return 0
    print(f"Индекс: {STRATEGY}, {len(chunks)} чанков. Прогонов: {len(runs)}.", flush=True)
    # Выдача поиска считается один раз: все варианты получают одни и те же чанки.
    # Вопросы нужны всем вариантам, ловушки — только тем, у кого они включены.
    with_traps = {question.id for question in traps} if any(variant.traps for variant, _ in runs) else set()
    needed = sorted({question.id for question in questions} | with_traps)
    bm25 = Bm25Index(chunks)
    by_id = {question.id: question for question in questions + traps}
    hits_by_id = {question_id: retrieve(by_id[question_id].question, chunks, bm25, ollama) for question_id in needed}
    # Пока меряется память модели, в памяти не должно быть никого другого.
    make_cold(ollama, EMBED_MODEL)
    try:
        for variant, seed in runs:
            examples = questions + (traps if variant.traps else [])
            run_variant(variant, seed, examples, hits_by_id, ollama, options)
            make_cold(ollama, variant.model)
    finally:
        for model in ollama.loaded_models():
            ollama.unload(model)
    return 0
