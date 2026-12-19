"""Поиск: вектор, BM25, слияние RRF, порог релевантности и фильтр.

Индекс собирает tools/build_index.py индексатором w5t1, здесь он только читается. Все три способа поиска работают
по одним и тем же чанкам, поэтому их выдачи сравнимы.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
# Локально индекс лежит в w7t1/index (его собирает tools/build_index.py), в образе — рядом с кодом:
# там структуры репозитория нет, поэтому путь задаётся окружением.
INDEX_DIR = Path(os.environ.get("INDEX_DIR") or PROJECT_DIR.parent / "index")

# Тот же префикс, что при построении индекса в w5t1: без него модель ищет хуже.
QUERY_PREFIX = "search_query: "
# Константа BM25 из классической формулы: стандартные значения, не подбирались.
BM25_K1 = 1.5
BM25_B = 0.75
# Общепринятая константа RRF: сглаживает вклад топовых позиций.
RRF_K = 60

# Токен — слово вместе с `_`, `-`, `.` внутри: так находятся `MAX_STEPS`, `HTTP 402`, `0.40.19`.
TOKEN_PATTERN = re.compile(r"[0-9A-Za-zА-Яа-яЁё]+(?:[._\-][0-9A-Za-zА-Яа-яЁё]+)*")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source: str
    section: str
    text: str
    vector: list[float]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    origin: str  # "vector", "bm25" или "rrf": по какому списку построена выдача


class RetrievalError(RuntimeError):
    """Индекс не найден или не читается."""


def load_chunks(strategy: str, index_dir: Path = INDEX_DIR) -> list[Chunk]:
    path = index_dir / f"index_{strategy}.json"
    if not path.is_file():
        raise RetrievalError(f"Нет индекса {path}. Соберите его: python3 w7t1/tools/build_index.py")
    raw = json.loads(path.read_text(encoding="utf-8"))["chunks"]
    return [
        Chunk(item["chunk_id"], item["source"], item["section"], item["text"], item["vector"])
        for item in raw
    ]


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_PATTERN.findall(text)]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def vector_ranking(chunks: list[Chunk], query_vector: list[float]) -> list[Hit]:
    scored = [Hit(chunk, cosine(query_vector, chunk.vector), "vector") for chunk in chunks]
    return sorted(scored, key=lambda hit: hit.score, reverse=True)


class Bm25Index:
    """BM25 по чанкам. Статистику строим один раз на стратегию нарезки."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks
        self._docs = [Counter(tokenize(chunk.text)) for chunk in chunks]
        self._lengths = [sum(doc.values()) for doc in self._docs]
        self._avg_length = sum(self._lengths) / len(self._lengths) if self._lengths else 0.0
        frequency: Counter[str] = Counter()
        for doc in self._docs:
            frequency.update(doc.keys())
        count = len(chunks)
        # Формула BM25 с IDF, сглаженным, чтобы редкие термины не давали отрицательный вес.
        self._idf = {
            term: math.log(1 + (count - df + 0.5) / (df + 0.5)) for term, df in frequency.items()
        }

    def ranking(self, query: str) -> list[Hit]:
        terms = tokenize(query)
        scored: list[Hit] = []
        for chunk, doc, length in zip(self._chunks, self._docs, self._lengths):
            score = 0.0
            for term in terms:
                if term not in doc:
                    continue
                tf = doc[term]
                norm = tf + BM25_K1 * (1 - BM25_B + BM25_B * length / self._avg_length)
                score += self._idf[term] * tf * (BM25_K1 + 1) / norm
            if score > 0:
                scored.append(Hit(chunk, score, "bm25"))
        return sorted(scored, key=lambda hit: hit.score, reverse=True)


def reciprocal_rank_fusion(rankings: list[list[Hit]], top: int) -> list[Hit]:
    """Складывает позиции из нескольких списков: не нужны веса и совпадение шкал оценок."""
    fused: dict[str, float] = {}
    by_id: dict[str, Chunk] = {}
    for ranking in rankings:
        for position, hit in enumerate(ranking, start=1):
            fused[hit.chunk.chunk_id] = fused.get(hit.chunk.chunk_id, 0.0) + 1.0 / (RRF_K + position)
            by_id[hit.chunk.chunk_id] = hit.chunk
    ordered = sorted(fused.items(), key=lambda pair: pair[1], reverse=True)[:top]
    return [Hit(by_id[chunk_id], score, "rrf") for chunk_id, score in ordered]


def apply_threshold(hits: list[Hit], threshold: float) -> list[Hit]:
    """Отсекает чанки с косинусом ниже абсолютного порога."""
    return [hit for hit in hits if hit.score >= threshold]
