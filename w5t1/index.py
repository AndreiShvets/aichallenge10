"""Индекс: эмбеддинги чанков, сохранение в JSON и поиск по косинусной близости.

У каждой стратегии нарезки свой файл индекса: сравнение идёт на двух
сохранённых индексах, а не на пересчёте.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from chunking import Chunk
from ollama_client import OllamaClient

PROJECT_DIR = Path(__file__).resolve().parent
INDEX_DIR = PROJECT_DIR / "index"
# nomic-embed-text обучена с префиксами: без них качество поиска заметно хуже.
DOCUMENT_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


@dataclass(frozen=True)
class IndexedChunk:
    chunk: Chunk
    vector: list[float]


@dataclass(frozen=True)
class Index:
    strategy: str
    model: str
    built_at: str
    entries: list[IndexedChunk]


def index_path(strategy: str, directory: Path = INDEX_DIR) -> Path:
    return directory / f"index_{strategy}.json"


def build_index(chunks: list[Chunk], strategy: str, client: OllamaClient) -> Index:
    vectors = client.embed([DOCUMENT_PREFIX + chunk.text for chunk in chunks])
    entries = [IndexedChunk(chunk, vector) for chunk, vector in zip(chunks, vectors)]
    return Index(strategy, client.model, datetime.now().isoformat(timespec="seconds"), entries)


def save_index(index: Index, directory: Path = INDEX_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = index_path(index.strategy, directory)
    payload = {
        "strategy": index.strategy,
        "model": index.model,
        "built_at": index.built_at,
        "dimension": len(index.entries[0].vector) if index.entries else 0,
        "chunks": [{**asdict(entry.chunk), "vector": _round(entry.vector)} for entry in index.entries],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def load_index(strategy: str, directory: Path = INDEX_DIR) -> Index:
    payload = json.loads(index_path(strategy, directory).read_text(encoding="utf-8"))
    entries = []
    for item in payload["chunks"]:
        vector = item.pop("vector")
        entries.append(IndexedChunk(Chunk(**item), vector))
    return Index(payload["strategy"], payload["model"], payload["built_at"], entries)


def search(index: Index, query_vector: list[float], top: int) -> list[tuple[float, IndexedChunk]]:
    scored = [(cosine(query_vector, entry.vector), entry) for entry in index.entries]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return scored[:top]


def embed_query(client: OllamaClient, query: str) -> list[float]:
    return client.embed([QUERY_PREFIX + query])[0]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def _round(vector: list[float]) -> list[float]:
    # Шесть знаков достаточно для косинуса, а файл индекса без них в 2–3 раза тяжелее.
    return [round(value, 6) for value in vector]

