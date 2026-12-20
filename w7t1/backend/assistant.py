"""Конвейер ответа на вопрос: поиск в индексе курса → локальная модель → проверка → облако.

Правило переключения — в коде, до генерации:

- в документах курса ничего не найдено → честный отказ без вызова модели (rules);
- найдено → локальная модель с компактным контекстом под её окно; ответ проходит четыре проверки;
- проверка провалена → тот же вопрос уходит в облако с полными фрагментами;
- облако не ответило → выдаётся локальный ответ вместе с замечаниями к нему.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import os
import re
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gigachat_client import GigaChatClient, default_ca_cert_files
from llm import Backend, LlmError
from metrics import METRICS
from ollama_client import OllamaClient, OllamaError
from config import VERSION, ServiceError, Settings
from rag import RagAnswer, ask, fit_context
from retrieval import (
    QUERY_PREFIX, Bm25Index, Chunk, apply_threshold, load_chunks, reciprocal_rank_fusion, tokenize,
    vector_ranking,
)
from verify import Quote, normalize

STRATEGY = "structure"
# Пороги поиска те же, что в w5t3–w6t5: выдача у всех вопросов одинаковая.
COSINE_THRESHOLD = 0.74
POOL = 10
FINAL_K = 5
# Документ нашли без вектора, только по словам (имя сервера, номер): такой вес у BM25 бывает лишь у точных попаданий.
BM25_CONTEXT_SCORE = 8.0
NOT_FOUND_ANSWER = ("В документах курса не нашлось ничего подходящего к этому вопросу. "
                    "Попробуйте назвать задачу или файл, о которых идёт речь.")
# Результат проверки ключа облака живёт так долго: авторизация при нерабочем ключе
# не должна повторяться при каждом опросе health.
CLOUD_HEALTH_TTL = 60.0
# Числа и латинские имена из ответа обязаны быть в вопросе или в цитатах: по ним видно, что ответ выдуман.
# Число — только самостоятельное: цифры внутри имени вроде w4t5 отдельными числами не считаются.
NUMBER = re.compile(r"(?<![\w-])\d+(?!\w)")
LATIN_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]{2,}")
# Имя задания в вопросе (w3t1): отбор ограничивается его документами и обзорными файлами курса.
TASK_NAME = re.compile(r"\b(w\d+t\d+)\b", re.IGNORECASE)
# Вопрос требует перечисления — ответ без разделителей на него не отвечает.
ENUM_QUESTION = re.compile(r"\b(какие|перечисл\w*|назови)\b", re.IGNORECASE)

Embedder = Callable[[str], list[float]]


@dataclass(frozen=True)
class Retrieval:
    """Что нашёл поиск и чем."""

    method: str  # "vector+bm25" или "bm25"
    best_cosine: float
    hits: list[Chunk]
    context_found: bool

    def to_dict(self) -> dict[str, Any]:
        return {"method": self.method, "best_cosine": self.best_cosine, "fragments": len(self.hits)}


@dataclass(frozen=True)
class Answer:
    """Ответ пользователю в той же форме, что в контракте."""

    question: str
    answer: str
    found: bool
    sources: list[dict[str, Any]]
    answered_by: str  # rules | local | cloud
    model: str
    local_attempts: int
    local_failures: list[str]
    cloud_failed: bool
    retrieval: Retrieval
    took_ms: int = 0  # проставляется в конце конвейера

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question, "answer": self.answer, "found": self.found, "sources": self.sources,
            "answered_by": self.answered_by, "model": self.model, "local_attempts": self.local_attempts,
            "local_failures": self.local_failures, "cloud_failed": self.cloud_failed,
            "retrieval": self.retrieval.to_dict(), "took_ms": self.took_ms,
        }


def unsupported_terms(answer: str, support: list[str], question: str = "") -> list[str]:
    """Числа и латинские имена из ответа, которых нет ни в вопросе, ни в подтверждающем тексте.

    Поддержка — процитированные строки и тексты самих процитированных фрагментов: модель может
    назвать верный факт из фрагмента, но процитировать соседнее предложение. То, что пользователь
    сам назвал в вопросе (сервер chain, папка w4t5), цитировать не нужно: признак придуманного
    ответа — новое по отношению и к вопросу, и к источнику.
    """
    haystack = " ".join([normalize(question), *(normalize(text) for text in support)])
    flat = normalize(answer)
    missing = []
    for token in (*NUMBER.findall(flat), *LATIN_NAME.findall(flat)):
        if not re.search(rf"(?<![\w-]){re.escape(token)}(?!\w)", haystack) and token not in missing:
            missing.append(token)
    return missing


def repeats_question(answer: str, question: str) -> bool:
    """Ответ сложен только из слов вопроса: «три слоя памяти» на вопрос «какие три слоя памяти».

    Такая фраза проходит проверку цитат — она действительно есть в источнике, — но ничего
    не сообщает. Значимые слова — от четырёх букв и числа; короткие («три», «это») не в счёт.
    Формы слов сравниваются точно, без морфологии: проверка консервативна и ловит только
    очевидные повторы — лучше пропустить тавтологию, чем забраковать содержательный ответ.
    """
    content = [token for token in tokenize(answer) if len(token) >= 4 or token.isdigit()]
    asked = set(tokenize(question))
    return bool(content) and all(token in asked for token in content)


def list_missing(answer: str, question: str) -> bool:
    """Вопрос требует перечисления («какие…»), а ответ — одна фраза без разделителей.

    «Три слоя с отдельными хранилищами» на вопрос «какие три слоя памяти»: не тавтология,
    цитата дословная, а имён слоёв нет. Единственное число («какая тема», «какой порт»)
    под правило не попадает.
    """
    if not ENUM_QUESTION.search(question):
        return False
    return not re.search(r"[,;]|\sи\s|\n", answer.lower())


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
    missing = unsupported_terms(answer.text, verified + answer.fragments, question)
    if missing:
        failures.append("ответ не подтверждён источником: " + ", ".join(missing[:3]))
    if repeats_question(answer.text, question):
        failures.append("ответ повторяет вопрос, не называя того, о чём спрашивают")
    if list_missing(answer.text, question):
        failures.append("вопрос требует перечисления, а ответ его не содержит")
    return failures


def _sources(quotes: list[Quote]) -> list[dict[str, Any]]:
    return [{"source": quote.source, "section": quote.section, "quote": quote.quote, "verified": quote.verified}
            for quote in quotes]


def _stub_embedding(text: str, dimension: int) -> list[float]:
    """Детерминированный вектор-заглушка: на вопрос и на документ даёт несравнимые векторы.

    Сходство с индексом выходит около нуля, поэтому контекст ищет один BM25 — и в ответе это видно.
    """
    blocks = [hashlib.sha256(f"{index}:{text}".encode("utf-8")).digest()
              for index in range(-(-dimension // 8))]
    raw = [int.from_bytes(block[start:start + 4], "little", signed=True)
           for block in blocks for start in range(0, 32, 4)][:dimension]
    norm = math.sqrt(sum(value * value for value in raw)) or 1.0
    return [value / norm for value in raw]


def make_embedder(ollama: OllamaClient | None, model: str, stub: bool, dimension: int) -> Embedder:
    """Эмбеддер вопроса. Ошибка связи единая — LlmError, её ловит поиск."""
    if stub:
        return lambda text: _stub_embedding(text, dimension)
    assert ollama is not None

    def embed(text: str) -> list[float]:
        try:
            return ollama.embed([QUERY_PREFIX + text], model)[0]
        except OllamaError as exc:
            raise LlmError(str(exc)) from exc

    return embed


class Assistant:
    """Индекс курса, модели и правило переключения между ними."""

    def __init__(self, settings: Settings, chunks: list[Chunk], embedder: Embedder,
                 local: Backend, cloud: Backend | None, ollama: OllamaClient | None = None) -> None:
        self.settings = settings
        self.chunks = chunks
        self.bm25 = Bm25Index(chunks)
        self.embedder = embedder
        self.local = local
        self.cloud = cloud
        self.ollama = ollama
        # У облака один клиент и один кэш токена: запросы к нему сериализуются.
        self._cloud_lock = threading.Lock()
        # Проверка health не ждёт идущего облачного ответа — у неё собственная блокировка.
        self._cloud_health_lock = threading.Lock()
        self._cloud_health: tuple[float, dict[str, Any]] | None = None

    def retrieve(self, question: str) -> Retrieval:
        """Вектор + BM25 со слиянием, как в w5t3. Без модели эмбеддингов остаётся один BM25.

        Если вопрос называет задание, отбор идёт только по его документам и обзорным файлам курса:
        иначе точное имя тонет в шуме (слово «чём» ловит куски про fetch_url) и в контекст
        попадают заголовки чужих заданий.
        """
        pool = self._pool(question)
        limited = pool is not self.chunks
        if not pool:
            # Названное задание не встречается в индексе вовсе: отвечать не из чего.
            return Retrieval("bm25", 0.0, [], False)
        lexical = (self.bm25 if not limited else Bm25Index(pool)).ranking(question)[:POOL]
        try:
            ranking = vector_ranking(pool, self.embedder(question))
            vector_hits = apply_threshold(ranking[:POOL], COSINE_THRESHOLD)
            best = ranking[0].score if ranking else 0.0
            channels = [vector_hits, lexical]
        except LlmError:
            vector_hits, best, channels = [], 0.0, [lexical]
        hits = [hit.chunk for hit in reciprocal_rank_fusion(channels, top=FINAL_K)]
        bm25_top = lexical[0].score if lexical else 0.0
        # Порог веса BM25 калиброван на всём индексе; внутри одной папки он ничего не значит.
        # Раз пользователь сам назвал документ, любой найденный в нём фрагмент — уже контекст.
        context_found = bool(hits) if limited else bool(vector_hits) or bm25_top >= BM25_CONTEXT_SCORE
        return Retrieval("vector+bm25" if len(channels) == 2 else "bm25", round(best, 4), hits, context_found)

    def _pool(self, question: str) -> list[Chunk]:
        """Документы для отбора: все или только названное задание.

        Если у задания есть свои документы, берутся только они: обзорные файлы, где оно лишь
        упомянуто, длинные (таблица задач — 2,5 тыс. знаков) и вытесняют их из бюджета контекста.
        Обзоры остаются на случай задания без своего README — его тема известна из таблицы задач.
        Незнакомое задание даёт пустой пул — тогда модель не привязывает вопрос к первому
        попавшемуся заголовку (было: «тема w6t1» → «AI Challenge 2026»).
        """
        names = {name.lower() for name in TASK_NAME.findall(question)}
        if not names:
            return self.chunks
        own = [chunk for chunk in self.chunks if chunk.source.split("/", 1)[0].lower() in names]
        overviews = [chunk for chunk in self.chunks
                     if "/" not in chunk.source and any(name in chunk.text.lower() for name in names)]
        return own or overviews

    def ask(self, question: str) -> Answer:
        """Один вопрос: поиск, локальная модель, проверка, при провале — облако."""
        started = time.monotonic()
        retrieval = self.retrieve(question)
        if not retrieval.context_found:
            return self._finish(Answer(question, NOT_FOUND_ANSWER, False, [], "rules", "", 0, [], False, retrieval), started)
        local: RagAnswer | None = ask(self.local, question, fit_context(retrieval.hits, self.settings.budget),
                                      self.settings.retries)
        assert local is not None
        failures = local_failures(local, question)
        if not failures:
            return self._finish(Answer(question, local.text, local.found, _sources(local.quotes), "local",
                                       self.local.model, local.attempts, [], False, retrieval), started)
        # Если локальная модель молчала, выдавать нечего — облако единственный шанс;
        # число её попыток всё равно попадает в ответ.
        usable = not local.unreachable
        try:
            cloud = self._ask_cloud(question, retrieval)
        except LlmError as exc:
            if not usable:
                raise LlmError(f"не ответила ни локальная модель, ни облако: {exc}") from exc
            return self._finish(Answer(question, local.text, local.found, _sources(local.quotes), "local",
                                       self.local.model, local.attempts, failures, True, retrieval), started)
        return self._finish(Answer(question, cloud.text, cloud.found, _sources(cloud.quotes), "cloud",
                                   self.cloud.model if self.cloud else "", local.attempts,
                                   failures, False, retrieval), started)

    def _ask_cloud(self, question: str, retrieval: Retrieval) -> RagAnswer:
        if self.cloud is None:
            raise LlmError("облако не настроено: нет ключа")
        with self._cloud_lock:
            cloud = ask(self.cloud, question, fit_context(retrieval.hits, None), self.settings.retries)
        if cloud.unreachable:
            raise LlmError(cloud.errors[-1] if cloud.errors else "облако не ответило")
        return cloud

    def health(self) -> dict[str, Any]:
        """Готовность компонентов без генерации: список моделей Ollama и одна авторизация в облаке."""
        chunks_ok = bool(self.chunks)
        cloud_model = "заглушка" if self.settings.stub else self.settings.cloud_model
        if self.settings.stub:
            local = {"ok": True, "model": "заглушка", "detail": ""}
            embedder = {"ok": True, "model": "заглушка", "detail": ""}
        else:
            local = self._component(self.settings.local_model, "локальная модель не скачана в Ollama")
            embedder = self._component(self.settings.embed_model, "модель эмбеддингов не скачана в Ollama")
        if self.settings.stub or self.cloud is None:
            cloud = ({"ok": True, "model": cloud_model, "detail": ""} if self.settings.stub
                     else {"ok": False, "model": cloud_model, "detail": "нет ключа GIGACHAT_CREDENTIALS"})
        else:
            cloud = self._cloud_component(cloud_model)
        ok = chunks_ok and local["ok"] and embedder["ok"]
        for component, state in (("index", chunks_ok), ("local", local["ok"]), ("embedder", embedder["ok"]), ("cloud", cloud["ok"])):
            METRICS.component(component, bool(state))
        return {"status": "ok" if ok else "degraded", "version": VERSION, "index": {"chunks": len(self.chunks)},
                "local": local, "cloud": cloud, "embedder": embedder}

    def _component(self, model: str, missing: str) -> dict[str, Any]:
        assert self.ollama is not None
        try:
            names = self.ollama.list_models()
        except OllamaError as exc:
            return {"ok": False, "model": model, "detail": f"Ollama не отвечает: {str(exc)[:120]}"}
        present = any(name in (model, f"{model}:latest") for name in names)
        return {"ok": present, "model": model, "detail": "" if present else missing}

    def _cloud_component(self, model: str) -> dict[str, Any]:
        assert self.cloud is not None
        now = time.monotonic()
        with self._cloud_health_lock:
            if self._cloud_health is None or now - self._cloud_health[0] >= CLOUD_HEALTH_TTL:
                problem = self.cloud.probe()
                self._cloud_health = (now, {"ok": problem is None, "model": model,
                                            "detail": "" if problem is None else problem})
            return self._cloud_health[1]

    @staticmethod
    def _finish(answer: Answer, started: float) -> Answer:
        return dataclasses.replace(answer, took_ms=int((time.monotonic() - started) * 1000))


def build_assistant(settings: Settings) -> Assistant:
    """Собирает сервис из настроек: индекс, Ollama, при наличии ключа — GigaChat."""
    chunks = load_chunks(STRATEGY, settings.index_dir)
    if not chunks:
        raise ServiceError(f"Индекс {settings.index_dir} пуст: сервису нечего искать.")
    ollama = OllamaClient(settings.ollama_url)
    embedder = make_embedder(None if settings.stub else ollama, settings.embed_model, settings.stub,
                             len(chunks[0].vector))
    if settings.stub:
        local: Backend = Backend("stub", "заглушка")
        cloud: Backend | None = Backend("stub", "заглушка")
    else:
        local = Backend("ollama", settings.local_model, ollama=ollama, num_ctx=settings.num_ctx,
                        max_tokens=settings.max_tokens)
        cloud = None
        if settings.gigachat_credentials:
            # Кэш токена — во временном каталоге: в контейнере код лежит у пользователя без прав на запись.
            cache = Path(os.environ.get("GIGACHAT_TOKEN_CACHE") or Path(tempfile.gettempdir()) / "gigachat_token.json")
            client = GigaChatClient(credentials=settings.gigachat_credentials, scope=settings.gigachat_scope,
                                    ca_cert_files=default_ca_cert_files(), token_cache_file=cache)
            cloud = Backend("gigachat", settings.cloud_model, gigachat=client, max_tokens=settings.max_tokens)
    return Assistant(settings, chunks, embedder, local, cloud, None if settings.stub else ollama)
