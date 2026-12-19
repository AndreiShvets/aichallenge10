"""RAG со строгой схемой ответа, проверкой и перезапросом.

Один запрос вместо двух (в w5t4 ответ и цитаты получали отдельно). На локальной модели
каждый запрос стоит десятки секунд обработки промпта, а повтор с тем же началом идёт
из кэша — поэтому cheaper исправить один ответ перезапросом, чем платить за второй запрос.

Схема гарантирует синтаксис, но не содержание: модель может вернуть верный ответ с пустым
списком источников. Содержание проверяет validate, при ошибках запрос повторяется с перечнем
ошибок в конце промпта (начало не меняется — срабатывает кэш префикса).

Промпт собирается по шаблону (TEMPLATES). Базовый повторяет промпт w6t3 слово в слово, поэтому
его результаты сравнимы с прошлой задачей; остальные меняют одно: порядок вывода, длину
инструкции или наличие примера.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from llm import Backend, Completion, LlmError, complete
from retrieval import Chunk
from verify import Quote, verify_quote

NO_ANSWER_PHRASE = "В фрагментах нет ответа"
DONT_KNOW_REPLY = "Не знаю: в базе нет ответа на этот вопрос. Уточните, пожалуйста, что именно вы ищете."
DEFAULT_RETRIES = 2
# Оценка токенов по символам: точного токенизатора без обработки промпта у Ollama нет
# (/api/tokenize в этой версии отсутствует). Коэффициент занижен против замеров
# (2.8–3.0 символа на токен), чтобы оценка завышала число токенов и бюджет не был превзойдён.
CHARS_PER_TOKEN = 2.7

RULES = (
    "Правила:\n"
    "- Если в фрагментах есть ответ на вопрос: found=true, в answer — сам ответ: полностью ответь "
    "на вопрос (если спрашивают «какие» — перечисли все), без лишних слов.\n"
    "- Заголовок фрагмента вида «wNtM — название» или «## Название» называет тему задания или раздела: "
    "если спрашивают о теме или содержании — это и есть ответ.\n"
    "- Если ответа в фрагментах нет: found=false, answer пустой, sources пустой. Не выдумывай ответ.\n"
    "- В sources — от 1 до 3 фрагментов, на которых основан ответ. В n запиши номер фрагмента "
    "из квадратных скобок.\n"
    "- В quote скопируй дословно строку или её часть из этого фрагмента, без изменений и без многоточий."
)
INTRO = (
    "Ты отвечаешь на вопрос по фрагментам документов. Опирайся только на фрагменты, "
    "не используй знания из других источников.\n"
    "Верни только JSON без пояснений, строго такого вида:\n"
)
JSON_EXAMPLE = '{"found": true, "answer": "...", "sources": [{"n": 1, "quote": "..."}]}'
INSTRUCTIONS = INTRO + f"{JSON_EXAMPLE}\n" + RULES

# Цитаты раньше ответа: тот же порядок зашит в схему — декодер пишет ключи по порядку свойств.
QUOTE_FIRST_INSTRUCTIONS = (
    INTRO
    + '{"found": true, "sources": [{"n": 1, "quote": "..."}], "answer": "..."}\n'
    "Сначала выпиши цитаты и только затем формулируй ответ — только на их основе.\n"
    + RULES
)
# Короткая инструкция: одна фраза задачи вместо блока правил.
SHORT_INSTRUCTIONS = (
    "Ответь на вопрос по фрагментам ниже, опираясь только на них.\n"
    "Верни только JSON без пояснений, строго такого вида:\n"
    f"{JSON_EXAMPLE}\n"
    "Если ответа в фрагментах нет — found=false, answer и sources пустые, не выдумывай. "
    "Отвечай полностью: если спрашивают «какие» — перечисли все; заголовок фрагмента называет "
    "тему задания или раздела. "
    "В sources укажи до 3 фрагментов: n — номер из квадратных скобок, quote — дословная строка из него."
)
# Пример ответа: разобранный фрагмент с чужим числом, чтобы копирование примера было видно.
FEWSHOT_EXAMPLE = (
    "Пример:\nФрагменты:\n"
    "[1] Источник: demo.md | раздел: запуск\nСервер отдаёт метрики на порту 9000.\n\n"
    "Вопрос: На каком порту сервер отдаёт метрики?\n"
    'Ответ: {"found": true, "answer": "Порт 9000.", '
    '"sources": [{"n": 1, "quote": "Сервер отдаёт метрики на порту 9000."}]}\n\n'
    "Теперь задание:\n"
)

TEMPLATES: tuple[tuple[str, str], ...] = (
    ("base", "базовый: правила, фрагменты, вопрос в конце (промпт w6t3)"),
    ("quote_first", "цитаты раньше ответа: порядок зашит в схему"),
    ("short", "короткая инструкция вместо блока правил"),
    ("fewshot", "пример ответа перед реальными фрагментами"),
)
TEMPLATE_NAMES = tuple(name for name, _ in TEMPLATES)


def answer_schema(template: str = "base") -> dict[str, Any]:
    """Схема ответа. Ключи идут в порядке свойств: декодер пишет JSON именно в этом порядке."""
    properties: dict[str, Any] = {
        "found": {"type": "boolean"},
        "answer": {"type": "string"},
        "sources": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["n", "quote"],
                "properties": {"n": {"type": "integer"}, "quote": {"type": "string"}},
            },
        },
    }
    if template == "quote_first":
        properties = {"found": properties["found"], "sources": properties["sources"],
                      "answer": properties["answer"]}
    return {"type": "object", "required": list(properties), "properties": properties}


class RagError(RuntimeError):
    """Ответ модели не удалось получить или разобрать."""


@dataclass(frozen=True)
class Fitted:
    """Чанк, поставленный в контекст: целиком (cut=0) или обрезанный до cut символов."""

    chunk: Chunk
    cut: int = 0

    @property
    def text(self) -> str:
        return self.chunk.text if not self.cut else self.chunk.text[:self.cut].rstrip() + " …"


def estimate_tokens(text: str) -> int:
    return max(1, round(len(text) / CHARS_PER_TOKEN))


def fit_context(chunks: list[Chunk], budget_tokens: int | None) -> list[Fitted]:
    """Кладёт чанки по порядку релевантности, пока их объём не превысит бюджет.

    Чанк, который не влезает целиком, обрезается до остатка, остальные отбрасываются:
    первый чанк самый релевантный, и терять его из-за жёсткой границы хуже, чем сократить хвост.
    budget_tokens — бюджет на сами фрагменты; инструкции и вопрос в него не входят.
    None — без ограничения (все выданные чанки целиком).
    """
    if budget_tokens is None:
        return [Fitted(chunk) for chunk in chunks]
    used = 0
    fitted: list[Fitted] = []
    for index, chunk in enumerate(chunks):
        header = fragment_header(chunk, index + 1)
        header_cost = estimate_tokens(header)
        remaining = budget_tokens - used
        full_cost = header_cost + estimate_tokens(chunk.text)
        if full_cost <= remaining:
            fitted.append(Fitted(chunk))
            used += full_cost
            continue
        # Хотя бы кусок самого релевантного чанка должен остаться при любом бюджете;
        # для остальных чанков кусочек короче 20 токенов не стоит места.
        if index == 0 or header_cost + 20 <= remaining:
            chars = max(1, int((remaining - header_cost) * CHARS_PER_TOKEN))
            fitted.append(Fitted(chunk, chars))
        break
    return fitted


def fragment_header(chunk: Chunk, number: int) -> str:
    """Фрагмент назван номером: модель возвращает номер, а номер с чанком связывает код.

    Копировать длинный идентификатор (structure:w4t5__README_md:1) модели не умеют:
    маленькая тащила в него весь заголовок, облачная отбрасывала префикс «structure:».
    """
    return f"[{number}] Источник: {chunk.source} | раздел: {chunk.section or '—'}"


def build_fragments(fitted: list[Fitted]) -> str:
    return "\n\n".join(f"{fragment_header(item.chunk, number)}\n{item.text}"
                        for number, item in enumerate(fitted, 1))


def build_answer_prompt(question: str, fitted: list[Fitted], template: str = "base") -> str:
    """Вопрос — в конце: при превышении окна Ollama отбрасывает начало промпта."""
    fragments = f"Фрагменты:\n{build_fragments(fitted)}\n\nВопрос: {question}"
    if template == "base":
        return f"{INSTRUCTIONS}\n\n{fragments}"
    if template == "quote_first":
        return f"{QUOTE_FIRST_INSTRUCTIONS}\n\n{fragments}"
    if template == "short":
        return f"{SHORT_INSTRUCTIONS}\n{fragments}"
    if template == "fewshot":
        return f"{INSTRUCTIONS}\n\n{FEWSHOT_EXAMPLE}{fragments}"
    raise RagError(f"Неизвестный шаблон промпта: {template}")


def parse_json_object(raw: str) -> dict[str, Any]:
    """Снимает обёртку ```json``` и разбирает объект. Всё остальное — ошибка модели."""
    body = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError as exc:
        raise RagError(f"ответ не JSON: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise RagError("ответ не JSON-объект")
    return parsed


def refusal(text: str) -> bool:
    return NO_ANSWER_PHRASE.lower() in text.lower()


@dataclass(frozen=True)
class Verdict:
    """Результат проверки одной попытки."""

    found: bool
    answer: str
    quotes: list[Quote]
    blocking: list[str] = field(default_factory=list)
    soft: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.blocking and not self.soft


def _fragment_number(value: Any, total: int) -> int | None:
    """Номер фрагмента или None. Число строкой («1») принимаем: облако отвечает без схемы."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        number = value
    elif isinstance(value, str) and value.strip().isascii() and value.strip().isdecimal():
        number = int(value.strip())
    else:
        return None
    return number if 1 <= number <= total else None


def validate(parsed: dict[str, Any], fitted: list[Fitted]) -> Verdict:
    """Проверяет содержание ответа. blocking — ответ выдавать нельзя, soft — можно с пометкой."""
    found = parsed.get("found")
    if not isinstance(found, bool):
        return Verdict(False, "", [], ["поле found должно быть true или false"])
    answer = parsed.get("answer")
    answer = answer.strip() if isinstance(answer, str) else ""
    if not found:
        return Verdict(False, "", [])
    blocking: list[str] = []
    if not answer:
        blocking.append("answer пуст, хотя found=true")
    sources = parsed.get("sources")
    if not isinstance(sources, list):
        return Verdict(True, answer, [], blocking + ["sources должен быть массивом"])
    if not sources:
        blocking.append("sources пуст: укажи хотя бы один фрагмент — его номер n и дословную цитату quote")
    quotes: list[Quote] = []
    soft: list[str] = []
    for number, item in enumerate(sources, 1):
        if not isinstance(item, dict):
            blocking.append(f"источник {number} — не объект")
            continue
        index = _fragment_number(item.get("n"), len(fitted))
        text = str(item.get("quote") or "").strip()
        if index is None:
            blocking.append(f"источник {number}: n должен быть номером фрагмента от 1 до {len(fitted)}, "
                            f"получено {item.get('n')!r}")
        elif not text:
            blocking.append(f"источник {number} (фрагмент {index}): quote пуст — скопируй дословно строку фрагмента")
        else:
            chunk = fitted[index - 1].chunk
            quote = Quote(chunk.source, chunk.section, chunk.chunk_id, text)
            quote_verified = verify_quote(quote, {chunk.chunk_id: chunk})
            quotes.append(Quote(chunk.source, chunk.section, chunk.chunk_id, text, quote_verified))
            if not quote_verified:
                soft.append(f"источник {number} (фрагмент {index}): цитата не найдена дословно в этом фрагменте. "
                            "Скопируй точный непрерывный кусок текста фрагмента.")
    return Verdict(True, answer, quotes, blocking, soft)


@dataclass
class RagAnswer:
    """Ответ пользователю и всё, что потребовалось, чтобы его получить."""

    text: str
    found: bool
    refused: bool
    quotes: list[Quote]
    valid: bool
    format_failed: bool
    retries: int
    attempts: int
    errors: list[str]
    attempt_log: list[dict[str, Any]]
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    first_attempt_seconds: float
    prompt_seconds: float
    prompt_chars: int
    prompt_tokens_est: int
    context_tokens: int
    truncated: bool
    first_token_seconds: float = 0.0  # первая попытка: до первого куска текста
    generation_seconds: float = 0.0
    load_seconds: float = 0.0  # больше нуля — модель грузилась в этом примере
    unreachable: bool = False  # ни одна попытка не дошла до модели: ошибка связи, а не ответа
    # Тексты процитированных фрагментов в том виде, в каком их видела модель: факты ответа
    # подтверждаются не только цитатой, но и фрагментом, на который она ссылается.
    fragments: list[str] = field(default_factory=list)

    @property
    def tokens_per_s(self) -> float:
        """Скорость генерации: выход, делённый на время генерации, по всем попыткам."""
        return self.completion_tokens / self.generation_seconds if self.generation_seconds > 0 else 0.0


def ask(backend: Backend, question: str, fitted: list[Fitted],
        max_retries: int = DEFAULT_RETRIES, template: str = "base") -> RagAnswer:
    """Ответ со строгой схемой, проверкой и перезапросами. Ошибки не бросает: уходят в формат.

    fitted — чанки, уже урезанные под бюджет контекста.
    """
    return _ask_prompt(backend, fitted, build_answer_prompt(question, fitted, template), max_retries, template)


def _ask_prompt(backend: Backend, fitted: list[Fitted], prompt: str, max_retries: int,
                template: str) -> RagAnswer:
    tail = ""
    log: list[dict[str, Any]] = []
    totals = Completion(text="")
    first_seconds = 0.0
    first_token_seconds = 0.0
    load_seconds = 0.0
    context_tokens = 0
    verdict: Verdict | None = None
    previous_text = ""
    transport_failures = 0
    attempt = 0
    while True:
        attempt += 1
        # При ошибке связи текста нет; при ошибке разбора текст модели сохраняем:
        # он уйдёт в повторный запрос и по нему распознаётся бессмысленный повтор.
        result = Completion(text="")
        hit_limit = False
        try:
            result = complete(backend, prompt + tail, answer_schema(template))
            if result.finish_reason == "length":
                hit_limit = True
                raise RagError("ответ оборван по лимиту токенов (finish=length): JSON не завершился")
            parsed = parse_json_object(result.text)
            verdict = validate(parsed, fitted)
            errors = verdict.blocking + verdict.soft
        except (LlmError, RagError) as exc:
            verdict = None
            errors = [str(exc)]
            transport_failures += isinstance(exc, LlmError)
        if attempt == 1:
            first_seconds = result.seconds
            context_tokens = result.prompt_tokens
            first_token_seconds = result.first_token_seconds
            load_seconds = result.load_seconds
        totals = Completion(
            text=result.text,
            prompt_tokens=totals.prompt_tokens + result.prompt_tokens,
            completion_tokens=totals.completion_tokens + result.completion_tokens,
            seconds=totals.seconds + result.seconds,
            first_token_seconds=totals.first_token_seconds + result.first_token_seconds,
            prompt_seconds=totals.prompt_seconds + result.prompt_seconds,
            generation_seconds=totals.generation_seconds + result.generation_seconds,
            load_seconds=totals.load_seconds + result.load_seconds,
            finish_reason=result.finish_reason,
        )
        log.append({"attempt": attempt, "errors": errors, "seconds": round(result.seconds, 2),
                    "prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens,
                    "first_token_seconds": round(result.first_token_seconds, 2),
                    "prompt_seconds": round(result.prompt_seconds, 2),
                    "generation_seconds": round(result.generation_seconds, 2),
                    "load_seconds": round(result.load_seconds, 2),
                    "tokens_per_s": round(result.tokens_per_s, 2),
                    "finish_reason": result.finish_reason,
                    # Сырой ответ нужен, чтобы разобрать «что отвалилось» после прогона.
                    "raw": result.text[:400]})
        if hit_limit:
            # Обрыв по лимиту переспрашивать бессмысленно: лимит тот же, и модель при
            # temperature=0 выдаёт столько же. Одна попытка экономит минуты на каждом таком ответе.
            log[-1]["hit_limit"] = True
            break
        if not errors or attempt > max_retries:
            break
        if previous_text and result.text == previous_text:
            # При temperature=0 модель повторяет тот же ответ: дальнейшие перезапросы только тратят время.
            log[-1]["repeated"] = True
            break
        previous_text = result.text
        tail += (f"\n\nПопытка {attempt} не прошла проверку. Твой ответ:\n{result.text[:600]}\n"
                 f"Ошибки:\n" + "\n".join(f"- {error}" for error in errors) +
                 "\nИсправь и верни JSON заново.")
    if verdict is None or verdict.blocking:
        # Не прошло проверку даже после перезапросов: ответ выдавать нельзя.
        text, found, refused, quotes, valid = "", bool(verdict and verdict.found), False, [], False
    elif not verdict.found:
        text, found, refused, quotes, valid = DONT_KNOW_REPLY, False, True, [], True
    else:
        text, found, refused, quotes, valid = verdict.answer, True, False, verdict.quotes, True
    return RagAnswer(
        text=text, found=found, refused=refused, quotes=quotes, valid=valid,
        format_failed=not valid, retries=attempt - 1, attempts=attempt, errors=errors,
        attempt_log=log,
        prompt_tokens=totals.prompt_tokens, completion_tokens=totals.completion_tokens,
        seconds=totals.seconds,
        first_attempt_seconds=first_seconds, prompt_seconds=totals.prompt_seconds,
        prompt_chars=len(prompt), prompt_tokens_est=estimate_tokens(prompt),
        context_tokens=context_tokens,
        fragments=[item.text for item in fitted if item.chunk.chunk_id in {quote.chunk_id for quote in quotes}],
        # Ollama режет промпт, только если он не влез в окно, — и тогда до половины окна, отбросив начало
        # (замер в w6t4); лимит ответа на обрезку не влияет. Оценка по символам: точного числа токенов
        # промпта до запроса Ollama не отдаёт.
        truncated=backend.num_ctx > 0 and estimate_tokens(prompt) > backend.num_ctx,
        first_token_seconds=first_token_seconds, generation_seconds=totals.generation_seconds,
        load_seconds=load_seconds,
        unreachable=attempt > 0 and transport_failures == attempt,
    )
