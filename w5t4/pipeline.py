"""Конвейер поиска: вектор, BM25, слияние, порог и переформулировка вопроса.

Конфигурация задаётся одним словом. Так прогон сравнивает варианты без правки кода.
"""

from __future__ import annotations

from dataclasses import dataclass

from gigachat_client import GigaChatClient
from ollama_client import OllamaClient
from retrieval import (
    Bm25Index,
    Chunk,
    Hit,
    apply_threshold,
    reciprocal_rank_fusion,
    vector_ranking,
)

# Порог косинуса зафиксирован заранее: нижняя граница фактов в наборе из 15 вопросов
# (см. README). Подбирать его по результатам прогона нельзя.
COSINE_THRESHOLD = 0.74
POOL = 10
FINAL_K = 5
QUERY_PREFIX = "search_query: "
# Переписывание короткое: длинный ответ тратит токены и уводит запрос от термина.
REWRITE_MAX_TOKENS = 120
REWRITE_PROMPT = (
    "Перепиши вопрос в короткий поисковый запрос для поиска по технической документации. "
    "Оставь имена функций, файлов, кодов ошибок, версий и чисел как есть, убери вежливые слова. "
    "Выведи только запрос, без пояснений.\n\nВопрос: {question}"
)


@dataclass(frozen=True)
class Config:
    name: str
    lexical: bool
    threshold: bool
    rewrite: bool


CONFIGS = (
    Config("vector", lexical=False, threshold=False, rewrite=False),
    Config("vector+filter", lexical=False, threshold=True, rewrite=False),
    Config("vector+bm25", lexical=True, threshold=False, rewrite=False),
    Config("vector+bm25+filter", lexical=True, threshold=True, rewrite=False),
    Config("rewrite", lexical=False, threshold=False, rewrite=True),
)


def rewrite_query(client: GigaChatClient, token: str, model: str, question: str) -> str:
    """Переписывает вопрос в поисковый запрос одним вызовом модели."""
    response = client.chat(token, model, REWRITE_PROMPT.format(question=question), max_tokens=REWRITE_MAX_TOKENS)
    text = (response.get("choices") or [{}])[0].get("message", {}).get("content")
    if not isinstance(text, str) or not text.strip():
        return question
    return text.strip()


@dataclass(frozen=True)
class Retrieved:
    hits: list[Hit]
    query_used: str


def retrieve(
    config: Config,
    question: str,
    rewritten: str,
    chunks: list[Chunk],
    bm25: Bm25Index,
    ollama: OllamaClient,
) -> Retrieved:
    query = rewritten if config.rewrite else question
    vector_vec = ollama.embed([QUERY_PREFIX + query])[0]
    vector_hits = vector_ranking(chunks, vector_vec)[:POOL]
    # Порог — по косинусу, поэтому применяется к векторной выдаче до слияния:
    # RRF-оценка другая шкала и порог 0.74 к ней неприменим.
    if config.threshold:
        vector_hits = apply_threshold(vector_hits, COSINE_THRESHOLD)
    if config.lexical:
        hits = reciprocal_rank_fusion([vector_hits, bm25.ranking(query)[:POOL]], top=POOL)
    else:
        hits = vector_hits
    return Retrieved(hits=hits[:FINAL_K], query_used=query)
