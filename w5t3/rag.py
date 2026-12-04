"""RAG-ответ: вопрос → поиск чанков → промпт с фрагментами → ответ GigaChat.

Индекс строит w5t1, здесь он только читается: один файл на стратегию нарезки.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gigachat_client import GigaChatClient
from ollama_client import OllamaClient

PROJECT_DIR = Path(__file__).resolve().parent
REPO_ROOT = PROJECT_DIR.parent
INDEX_DIR = REPO_ROOT / "w5t1" / "index"
# Тот же префикс, что при построении индекса в w5t1: без него модель ищет хуже.
QUERY_PREFIX = "search_query: "
# 400 обрывало ответы на середине формулы: проверка тогда считала бы обрыв ошибкой модели.
ANSWER_MAX_TOKENS = 1000
NO_ANSWER_PHRASE = "В фрагментах нет ответа"


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    source: str
    section: str
    score: float
    text: str


@dataclass(frozen=True)
class Answer:
    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str


class RagError(RuntimeError):
    """Индекса нет или ответ модели не получен."""


def load_entries(strategy: str, index_dir: Path = INDEX_DIR) -> list[dict[str, Any]]:
    path = index_dir / f"index_{strategy}.json"
    if not path.is_file():
        raise RagError(f"Нет индекса {path}. Постройте его в w5t1: python3 main.py build")
    return json.loads(path.read_text(encoding="utf-8"))["chunks"]


def retrieve(entries: list[dict[str, Any]], query_vector: list[float], top: int) -> list[Hit]:
    scored = [(cosine(query_vector, entry["vector"]), entry) for entry in entries]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [
        Hit(entry["chunk_id"], entry["source"], entry["section"], score, entry["text"])
        for score, entry in scored[:top]
    ]


def search(ollama: OllamaClient, entries: list[dict[str, Any]], question: str, top: int) -> list[Hit]:
    query_vector = ollama.embed([QUERY_PREFIX + question])[0]
    return retrieve(entries, query_vector, top)


def build_rag_prompt(question: str, hits: list[Hit]) -> str:
    fragments = "\n\n".join(
        f"[Источник: {hit.source}, раздел: {hit.section or '—'}]\n{hit.text}" for hit in hits
    )
    return (
        "Ответь на вопрос, опираясь только на фрагменты ниже. "
        f"Если в фрагментах ответа нет, напиши: «{NO_ANSWER_PHRASE}». "
        "Не используй знания из других источников.\n\n"
        f"Фрагменты:\n{fragments}\n\n"
        f"Вопрос: {question}"
    )


def ask(
    client: GigaChatClient,
    token: str,
    model: str,
    prompt: str,
) -> Answer:
    response = client.chat(token, model, prompt, max_tokens=ANSWER_MAX_TOKENS)
    choice = (response.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    text = message.get("content")
    if not isinstance(text, str):
        raise RagError(f"В ответе нет текста: {str(response)[:200]}")
    usage = response.get("usage") or {}
    return Answer(
        text=text.strip(),
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        completion_tokens=int(usage.get("completion_tokens") or 0),
        finish_reason=str(choice.get("finish_reason") or ""),
    )


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0
