"""Индекс приватных заметок: строится на устройстве и хранится только на нём.

Формат тот же, что у индекса w5t1, поэтому поиск по приватным заметкам идёт тем же кодом
(retrieval.py). Нарезка — по заголовкам; раздел длиннее MAX_CHARS режется по абзацам.
Эмбеддинги считаются локальной моделью Ollama: заметки не покидают устройство и на этапе индексации.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ollama_client import OllamaClient
from retrieval import Chunk, RetrievalError

PROJECT_DIR = Path(__file__).resolve().parent
PRIVATE_DIR = PROJECT_DIR / "private_notes"
PRIVATE_INDEX_DIR = PROJECT_DIR / "private_index"
INDEX_FILE = PRIVATE_INDEX_DIR / "index_private.json"
STRATEGY = "private"
# Источник приватного чанка начинается с этой папки: по префиксу маршрутизатор узнаёт приватные данные.
SOURCE_PREFIX = "private_notes/"
# Как лимит раздела структурной нарезки w5t1: чанк больше не теряет соседний абзац.
MAX_CHARS = 1500


@dataclass(frozen=True)
class Note:
    source: str  # например, "private_notes/finance.md"
    section: str
    text: str


def _split_long(parts: list[str], source: str, section: str) -> list[Note]:
    """Абзацы накопляются до MAX_CHARS; абзац длиннее лимита становится отдельным чанком."""
    notes: list[Note] = []
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            notes.append(Note(source, section, "\n".join(buffer).strip()))
            buffer.clear()

    for part in parts:
        if buffer and sum(len(item) for item in buffer) + len(part) > MAX_CHARS:
            flush()
        buffer.append(part)
    flush()
    return notes


def split_note(text: str, source: str) -> list[Note]:
    """Режет по заголовкам любого уровня; имя раздела — ближайший заголовок сверху."""
    notes: list[Note] = []
    section = ""
    lines: list[str] = []

    def flush() -> None:
        if lines:
            notes.extend(_split_long("\n".join(lines).strip().split("\n\n"), source, section))
            lines.clear()

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("<!--"):
            continue
        if stripped.startswith("#"):
            flush()
            section = stripped.lstrip("#").strip()
            continue
        lines.append(line)
    flush()
    return [note for note in notes if note.text]


def notes() -> list[Note]:
    files = sorted(PRIVATE_DIR.glob("*.md"))
    if not files:
        raise RetrievalError(f"Нет приватных заметок в {PRIVATE_DIR}.")
    return [note for path in files
            for note in split_note(path.read_text(encoding="utf-8"), SOURCE_PREFIX + path.name)]


def _load(payload: dict) -> list[Chunk]:
    return [Chunk(item["chunk_id"], item["source"], item["section"], item["text"], item["vector"])
            for item in payload["chunks"]]


def load() -> list[Chunk]:
    if not INDEX_FILE.is_file():
        raise RetrievalError(f"Нет индекса {INDEX_FILE}. Его строит ensure().")
    return _load(json.loads(INDEX_FILE.read_text(encoding="utf-8")))


def build(ollama: OllamaClient) -> dict:
    items = notes()
    # Без префикса search_query: им помечается запрос, а документ остаётся как есть (как в w5t1).
    vectors = ollama.embed([note.text for note in items])
    return {
        "strategy": STRATEGY,
        "model": "nomic-embed-text:latest",
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "dimension": len(vectors[0]) if vectors else 0,
        "chunks": [{"chunk_id": f"private:{Path(note.source).stem}:{number}", "source": note.source,
                    "section": note.section, "text": note.text, "vector": vector}
                   for number, (note, vector) in enumerate(zip(items, vectors), 1)],
    }


def ensure(ollama: OllamaClient) -> list[Chunk]:
    """Отдаёт чанки приватного индекса, перестроив его, если заметки новее индекса."""
    newest_note = max(path.stat().st_mtime for path in PRIVATE_DIR.glob("*.md"))
    if INDEX_FILE.is_file() and INDEX_FILE.stat().st_mtime >= newest_note:
        return load()
    PRIVATE_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_FILE.write_text(json.dumps(build(ollama), ensure_ascii=False), encoding="utf-8")
    return load()
