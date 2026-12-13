"""Цитата из фрагмента и её сверка с исходным чанком.

Цитата подтверждена, если её текст дословно входит в чанк с тем же chunk_id.
Пробелы и регистр не сравниваем: модель часто меняет переносы строк, но не слова.
Смысловую проверку (ответ против цитат) здесь не делаем: это отдельная задача.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from retrieval import Chunk


@dataclass(frozen=True)
class Quote:
    source: str
    section: str
    chunk_id: str
    quote: str
    verified: bool = False


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def verify_quote(quote: Quote, chunks_by_id: dict[str, Chunk]) -> bool:
    chunk = chunks_by_id.get(quote.chunk_id)
    if chunk is None or not quote.quote.strip():
        return False
    return normalize(quote.quote) in normalize(chunk.text)
