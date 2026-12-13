"""Гибридный конвейер: маршрутизатор в коде и каскад «локально → проверка → облако».

Правило переключения — функция decide: она смотрит на признаки запроса, посчитанные кодом,
и никаких промптов. Три исхода:
  - local   — только локальная модель: офлайн или приватные данные (облако не получит их никогда);
  - cloud   — сразу облако: промпт не влезает в окно локальной модели или вопрос вне базы знаний;
  - cascade — сначала локальная модель; если ответ не прошёл проверку — облако.

Проверка локального ответа тоже без модели: формат, отказ при найденном контексте, дословность
цитат и то, что числа и имена из ответа есть в подтверждённых цитатах.
"""

from __future__ import annotations

import dataclasses
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

from judge import is_answer_correct, normalize
from llm import Backend, GatewayBlocked, GatewayClient, LlmError, complete
from ollama_client import OllamaClient
from privacy import private_prefixes, private_words, sensitive_reasons
from rag import DEFAULT_RETRIES, Fitted, RagAnswer, ask, build_answer_prompt, estimate_tokens, fit_context
from retrieval import Bm25Index, Chunk, Hit, apply_threshold, load_chunks, reciprocal_rank_fusion, vector_ranking

import private_index

STRATEGY = "structure"
# Порог и топ те же, что в w5t3–w6t4: выдача поиска у всех запросов одинаковая.
COSINE_THRESHOLD = 0.74
POOL = 10
FINAL_K = 5
PRIVATE_K = 3
# Поиск по заметкам дополнен совпадением по приставкам слов: столько букв обязаны совпасть.
PREFIX_MATCH_LENGTH = 6
QUERY_PREFIX = "search_query: "
MODES = ("auto", "local", "cloud")
LOCAL = "local"
CLOUD = "cloud"
CASCADE = "cascade"
CLOUD_LABELS = {"gigachat": "GigaChat", "veai": "Veai terra"}
# Числа и латинские имена из ответа обязаны быть в вопросе или в цитатах: по ним видно, что ответ выдуман.
# Число — только самостоятельное: цифры внутри имени вроде w4t5 отдельными числами не считаются.
NUMBER = re.compile(r"(?<![\w-])\d+(?!\w)")
LATIN_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]{2,}")
# Задание («напиши», «объясни», «переведи») — не вопрос по документам: его отправляют в облако как общее.
# Косинус и BM25 этого не различают: у вопроса про TCP/UDP сходство с базой 0,77, у вопроса про порт — 0,74.
GENERAL_INTENT = re.compile(
    r"^(?:пожалуйста,?\s+)?(?:напиши|написать|объясни|объяснить|объяснив|посоветуй|посоветовать|переведи|перевести|"
    r"придумай|придумать|сочини|сочинить|перескажи|пересказать|суммируй|суммировать|реши|решить|вычисли|вычислить|"
    r"считай|посчитай|сколько будет|во сколько раз|что больше|что меньше|назови (?:три|3|пять|5|десять|10)\b)",
    re.IGNORECASE)
# Документ нашли без вектора, только по словам (имя сервера, номер): такой вес у BM25 бывает лишь у точных попаданий.
BM25_CONTEXT_SCORE = 8.0
# Сходство с приватной заметкой само по себе мало говорит, но очень высокое — верный признак.
PRIVATE_VECTOR_SCORE = 0.80


@dataclass(frozen=True)
class Settings:
    mode: str = "auto"  # auto | local | cloud
    cloud: str = "gigachat"  # провайдер каскада и прямой отправки
    model: str = "qwen2.5:7b"
    num_ctx: int = 4096
    budget: str = "500"
    max_tokens: int = 700
    retries: int = DEFAULT_RETRIES


@dataclass(frozen=True)
class Features:
    """Признаки запроса, посчитанные кодом до обращения к модели."""

    private: bool
    private_reason: str
    context_found: bool  # вопрос по документам базы, а не общее задание
    prompt_fits: bool  # промпт с полным контекстом влезает в окно локальной модели
    prompt_tokens: int
    general_intent: bool = False  # начинается со «напиши», «объясни», «переведи» и подобного


def decide(features: Features, settings: Settings, offline_reason: str) -> tuple[str, str]:
    """Правило переключения. Возвращает маршрут и причину — её увидит пользователь."""
    if offline_reason:
        return LOCAL, offline_reason
    if features.private:
        return LOCAL, f"приватные данные ({features.private_reason}) не покидают устройство"
    if settings.mode == "cloud":
        return CLOUD, "режим «только облако»"
    if not features.prompt_fits:
        return CLOUD, f"промпт {features.prompt_tokens} токенов не влезает в окно {settings.num_ctx}"
    if not features.context_found:
        return CLOUD, "вопрос вне базы знаний"
    return CASCADE, "каскад: локальная модель, при провале проверки — облако"


def unsupported_terms(answer: str, quotes: list[str], question: str = "") -> list[str]:
    """Числа и латинские имена из ответа, которых нет ни в вопросе, ни в одной подтверждённой цитате.

    То, что пользователь сам назвал в вопросе (сервер chain, папка w4t5), цитировать не нужно:
    признак придуманного ответа — новое по отношению и к вопросу, и к цитатам.
    """
    haystack = " ".join([normalize(question), *(normalize(quote) for quote in quotes)])
    flat = normalize(answer)
    missing = []
    for token in (*NUMBER.findall(flat), *LATIN_NAME.findall(flat)):
        if not re.search(rf"(?<![\w-]){re.escape(token)}(?!\w)", haystack) and token not in missing:
            missing.append(token)
    return missing


def local_failures(answer: RagAnswer, question: str = "") -> list[str]:
    """Почему локальный ответ нельзя выдать без облака. Пусто — проверка пройдена."""
    if answer.format_failed:
        return ["формат не прошёл проверку после перезапросов"]
    if answer.refused:
        return ["отказ, хотя контекст найден"]
    failures: list[str] = []
    verified = [quote.quote for quote in answer.quotes if quote.verified]
    if len(verified) < len(answer.quotes):
        failures.append(f"цитата не найдена дословно ({len(answer.quotes) - len(verified)} из {len(answer.quotes)})")
    missing = unsupported_terms(answer.text, verified, question)
    if missing:
        failures.append("ответ не подтверждён цитатами: " + ", ".join(missing[:3]))
    return failures


@dataclass
class Outcome:
    """Результат одного запроса: что увидел пользователь и куда ушли данные."""

    question: str
    route: str = ""
    route_reason: str = ""
    answered_by: str = ""  # local или cloud
    model: str = ""
    text: str = ""
    refused: bool = False
    valid: bool = False
    quotes: list[dict[str, Any]] = field(default_factory=list)
    local_failures: list[str] = field(default_factory=list)
    private: bool = False
    left_device: bool = False  # вопрос и контекст ушли в облако
    sent_chars: int = 0  # сколько символов отправлено (первая попытка)
    kept_chars: int = 0  # сколько символов вопроса и контекста осталось на устройстве
    local_tokens: int = 0
    cloud_tokens: int = 0
    cloud_seconds: float = 0.0
    local_attempts: int = 0
    seconds: float = 0.0
    error: str = ""

    @property
    def label(self) -> str:
        """Пометка, по которой видно, кто ответил и почему."""
        if self.error:
            return f"ошибка · {self.error[:120]}"
        where = "локально" if self.answered_by == LOCAL else "облако"
        label = f"{where} · {self.model} · {self.route_reason}"
        if self.answered_by == LOCAL and self.local_failures and self.route != CASCADE:
            label += " · проверка не пройдена: " + "; ".join(self.local_failures)
        return label


@dataclass
class Environment:
    """Всё, что нужно конвейеру: настройки, модель, индексы, шлюз и состояние облака."""

    settings: Settings
    ollama: OllamaClient
    chunks: list[Chunk]
    bm25: Bm25Index
    private_chunks: list[Chunk]
    private_bm25: Bm25Index
    gateway: GatewayClient | None = None
    offline_reason: str = ""
    cloud: dict[str, Any] = field(default_factory=dict)  # ответ /health
    private_prefixes: set[str] = field(default_factory=set)  # приставки слов, которые есть только в приватных заметках


def build_environment(settings: Settings, gateway: GatewayClient | None) -> Environment:
    chunks = load_chunks(STRATEGY)
    private_chunks = private_index.ensure(OllamaClient())
    return Environment(settings, OllamaClient(), chunks, Bm25Index(chunks), private_chunks,
                       Bm25Index(private_chunks), gateway,
                       private_prefixes=private_prefixes(private_chunks, chunks))


def refresh_cloud(environment: Environment) -> None:
    """Спрашивает шлюз и решает, доступно ли облако. Причина офлайна попадёт в пометку ответа."""
    environment.offline_reason = ""
    environment.cloud = {}
    if environment.settings.mode == "local":
        environment.offline_reason = "режим «только локально»"
        return
    if environment.gateway is None:
        environment.offline_reason = "офлайн: шлюз облака не настроен"
        return
    environment.cloud = environment.gateway.health() or {}
    if not environment.cloud:
        environment.offline_reason = f"офлайн: шлюз не отвечает ({environment.gateway.url})"
    elif environment.settings.cloud not in (environment.cloud.get("providers") or []):
        environment.offline_reason = f"офлайн: у шлюза нет ключа для {environment.settings.cloud}"
    elif not (environment.cloud.get("online") or {}).get(environment.settings.cloud):
        environment.offline_reason = f"офлайн: нет сети до {environment.settings.cloud}"


@dataclass(frozen=True)
class SearchResult:
    hits: list[Chunk]  # выдача для промпта: вектор + BM25 со слиянием
    best_cosine: float  # лучшее косинусное сходство по вектору
    vector_found: bool  # есть ли векторное попадание выше порога
    bm25_top: float  # лучший счёт BM25


def prefix_ranking(question: str, chunks: list[Chunk], top: int = POOL) -> list[Hit]:
    """Лексический поиск по приставкам слов. В BM25 нет словоизменения («приём» ≠ «приёмы»,
    «стоматолог» ≠ «стоматолога»), а заметки короткие: одно слово решает, нашёлся ли нужный чанк.

    Чанк набирает балл за каждый свой токен, совпадающий с вопросом минимум по PREFIX_MATCH_LENGTH букв.
    Остаются чанки не слабее половины лучшего: упоминание вскользь рядом с заметкой, где слово ключевое,
    только сбивает модель — с тремя «паролями» в контексте она отказывается отвечать про Wi-Fi.
    """
    words = [word.lower() for word in re.findall(r"[А-Яа-яЁёA-Za-z]{6,}", question)]
    scored: list[tuple[float, int, Chunk]] = []
    for position, chunk in enumerate(chunks):
        tokens = re.findall(r"[а-яёa-z]{4,}", f"{chunk.section}\n{chunk.text}".lower())
        score = sum(max((len(os.path.commonprefix([token, word])) for word in words), default=0) for token in tokens)
        if score >= PREFIX_MATCH_LENGTH:
            scored.append((score, position, chunk))
    ordered = sorted(scored, key=lambda item: (-item[0], item[1]))
    if not ordered:
        return []
    return [Hit(chunk, score / 100.0, "prefix") for score, _, chunk in ordered if score * 2 >= ordered[0][0]][:top]


def search(question: str, chunks: list[Chunk], bm25: Bm25Index, ollama: OllamaClient, top: int,
           by_prefix: bool = False) -> SearchResult:
    """Вектор + BM25 со слиянием, как в w5t4, и сырые сигналы для маршрутизатора."""
    vector = ollama.embed([QUERY_PREFIX + question])[0]
    ranking = vector_ranking(chunks, vector)
    vector_hits = apply_threshold(ranking[:POOL], COSINE_THRESHOLD)
    lexical = bm25.ranking(question)[:POOL]
    channels = [vector_hits, lexical] + ([prefix_ranking(question, chunks)] if by_prefix else [])
    merged = reciprocal_rank_fusion(channels, top=top)
    # Облако получает ту же пятёрку, что и локальная модель. Весь пул кандидатов (10–18 фрагментов)
    # проверен и отвергнут: базовый GigaChat тонет в длинной выдаче и отказывается даже там,
    # где с пятёркой отвечал верно.
    return SearchResult([hit.chunk for hit in merged], ranking[0].score if ranking else 0.0,
                        bool(vector_hits), lexical[0].score if lexical else 0.0)


def _fill(outcome: Outcome, answer: RagAnswer, model: str) -> None:
    outcome.text = answer.text
    outcome.refused = answer.refused
    outcome.valid = answer.valid
    outcome.quotes = [dataclasses.asdict(quote) for quote in answer.quotes]
    outcome.model = model


def _budget(settings: Settings, question: str, hits: list[Chunk]) -> int | None:
    """Бюджет на чанки: заданный; если промпт с ним не влезает в окно — первый влезающий из убывающих.

    Каскад достаётся только промптам, которые влезают, поэтому усечение нужно лишь локальному маршруту:
    приватным вопросам и офлайну. На чанки оставляется окно без ста токенов про запас.
    """
    wanted = None if settings.budget == "full" else int(settings.budget)
    for candidate in (wanted, 1000, 500, 300, 150):
        if candidate is not None and estimate_tokens(build_answer_prompt(question, fit_context(hits, candidate))) <= settings.num_ctx - 100:
            return candidate
    return 50


def _local_rag(outcome: Outcome, environment: Environment, question: str, hits: list[Chunk],
               budget: int | None) -> RagAnswer:
    backend = Backend("ollama", environment.settings.model, environment.ollama, environment.settings.num_ctx,
                      environment.settings.max_tokens)
    fitted = fit_context(hits, budget)
    answer = ask(backend, question, fitted, environment.settings.retries)
    _fill(outcome, answer, environment.settings.model)
    outcome.kept_chars = len(question) + sum(len(item.text) for item in fitted)
    outcome.local_tokens = answer.prompt_tokens + answer.completion_tokens
    outcome.local_attempts = answer.attempts
    return answer


def _free_text(outcome: Outcome, backend: Backend, question: str) -> None:
    result = complete(backend, question, None)
    outcome.text, outcome.model, outcome.valid = result.text, backend.model or backend.provider, True
    if backend.provider == "ollama":
        outcome.kept_chars = len(question)
        outcome.local_tokens = result.prompt_tokens + result.completion_tokens
    else:
        outcome.left_device, outcome.sent_chars = True, len(question)
        outcome.cloud_tokens = result.prompt_tokens + result.completion_tokens
        outcome.cloud_seconds = result.seconds


def _cloud_backend(environment: Environment, tag: str) -> Backend:
    return Backend(environment.settings.cloud, CLOUD_LABELS[environment.settings.cloud], gateway=environment.gateway,
                   max_tokens=environment.settings.max_tokens, tag=tag)


def _cloud_rag(outcome: Outcome, environment: Environment, question: str, hits: list[Chunk], tag: str) -> None:
    backend = _cloud_backend(environment, tag)
    answer = ask(backend, question, fit_context(hits, None), environment.settings.retries)
    _fill(outcome, answer, backend.model)
    outcome.left_device, outcome.sent_chars = True, answer.prompt_chars
    outcome.cloud_tokens = answer.prompt_tokens + answer.completion_tokens
    outcome.cloud_seconds = answer.seconds
    outcome.local_attempts = answer.attempts


@dataclass(frozen=True)
class Plan:
    """Решение маршрутизатора до генерации: что найдено, по каким сигналам и куда направлен вопрос."""
    docs: SearchResult
    notes: SearchResult
    words: list[str]  # слова вопроса, которые встречаются только в личных заметках
    features: Features
    route: str
    reason: str


def plan(question: str, environment: Environment) -> Plan:
    """Ищет в обеих базах, извлекает сигналы и применяет правило. Модель не вызывается."""
    settings = environment.settings
    docs = search(question, environment.chunks, environment.bm25, environment.ollama, FINAL_K)
    notes = search(question, environment.private_chunks, environment.private_bm25, environment.ollama, PRIVATE_K,
                   by_prefix=True)
    # Приватный вопрос узнаётся по словам, которые встречаются только в заметках, по шаблонам секретов
    # в самом вопросе и по очень высокому сходству с заметкой.
    words = private_words(question, environment.private_prefixes)
    sensitive = sensitive_reasons(question)
    reasons = []
    if words:
        reasons.append("слова из приватных заметок: " + ", ".join(words[:3]))
    if sensitive:
        reasons.append("в вопросе: " + ", ".join(sensitive))
    if notes.best_cosine >= PRIVATE_VECTOR_SCORE:
        reasons.append(f"сходство с заметкой {notes.best_cosine:.2f}")
    general = bool(GENERAL_INTENT.match(question.strip()))
    prompt_tokens = estimate_tokens(build_answer_prompt(question, fit_context(docs.hits, None)))
    features = Features(
        private=bool(reasons), private_reason="; ".join(reasons),
        # Вопрос по документам нашли вектором или точным лексическим попаданием — и это не общее задание.
        context_found=not general and (docs.vector_found or docs.bm25_top >= BM25_CONTEXT_SCORE),
        prompt_fits=prompt_tokens <= settings.num_ctx, prompt_tokens=prompt_tokens, general_intent=general)
    route, reason = decide(features, settings, environment.offline_reason)
    return Plan(docs, notes, words, features, route, reason)


def answer(question: str, environment: Environment) -> Outcome:
    """Один запрос: поиск, маршрут, генерация, проверка."""
    started = time.monotonic()
    outcome = Outcome(question)
    settings = environment.settings
    try:
        decision = plan(question, environment)
        found, found_notes, words, features = decision.docs, decision.notes, decision.words, decision.features
        hits, private_hits = found.hits, found_notes.hits
        outcome.private = features.private
        outcome.route, outcome.route_reason = decision.route, decision.reason
        if outcome.route == LOCAL:
            outcome.answered_by = LOCAL
            # Вопрос о личных заметках — по словам из заметок или очень высокому сходству с ними — получает
            # только заметки: документация к нему не относится, а пороги поиска по общей базе он всё равно
            # задевает (лексика 8.03 при пороге 8.0). Чужой фрагмент рядом с заметкой сбивает локальную
            # модель с толку: на одних заметках она отвечает, с посторонним куском README — отказывается.
            about_notes = bool(words) or found_notes.best_cosine >= PRIVATE_VECTOR_SCORE
            documents = hits if features.context_found and not words else []
            context = private_hits + documents if about_notes else documents
            # Ответ по документам — только если есть что подставить: заметки или найденный документ.
            # Иначе вопрос без контекста (например, с одним лишь номером телефона) — локальной модели как есть.
            if context:
                local = _local_rag(outcome, environment, question, context, _budget(settings, question, context))
                outcome.local_failures = local_failures(local, question)
            else:
                _free_text(outcome, Backend("ollama", settings.model, environment.ollama, settings.num_ctx,
                                            settings.max_tokens), question)
                outcome.route_reason += " — ответ локальной модели без проверки"
        elif outcome.route == CLOUD:
            outcome.answered_by = CLOUD
            if not features.context_found:
                _free_text(outcome, _cloud_backend(environment, "direct"), question)
            else:
                _cloud_rag(outcome, environment, question, hits, "direct")
        else:
            outcome.answered_by = LOCAL
            local = _local_rag(outcome, environment, question, hits, _budget(settings, question, hits))
            failures = local_failures(local, question)
            outcome.local_failures = failures
            if not failures:
                outcome.route_reason = "каскад: проверка пройдена"
            else:
                outcome.route_reason = "каскад: локальная модель не прошла проверку — " + "; ".join(failures)
                try:
                    _cloud_rag(outcome, environment, question, hits, "cascade")
                    outcome.answered_by = CLOUD
                except GatewayBlocked as exc:
                    # Данные не ушли: остаётся локальный ответ, и пользователь видит, почему.
                    outcome.route_reason += " — шлюз не пропустил данные: " + "; ".join(exc.reasons) + "; ответ локальный"
                except LlmError as exc:
                    # Шлюз замолчал или облако не ответило: дальше работаем как в офлайне.
                    environment.offline_reason = f"офлайн: облако недоступно ({str(exc)[:60]})"
                    outcome.route_reason += f" — облако недоступно ({str(exc)[:60]}); ответ локальный"
    except LlmError as exc:
        outcome.error = str(exc)
    outcome.seconds = time.monotonic() - started
    return outcome


def correct(outcome: Outcome, expected: list[list[str]]) -> bool | None:
    """Верен ли ответ по ожиданиям из набора; None — ожиданий нет или ответа не было."""
    if not expected or outcome.refused or not outcome.text or outcome.error:
        return None if not expected else False
    return is_answer_correct(outcome.text, expected)
