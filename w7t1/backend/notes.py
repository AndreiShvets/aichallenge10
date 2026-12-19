"""Заметки студента по курсу: JSON-файл по устройству (client_id), без аккаунтов.

Хранение намеренно простое — один файл с атомарной заменой: заметок мало, читают и пишут
их редко, а переживать перезапуск сервиса они должны без базы данных.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any

MAX_NOTES_PER_CLIENT = 200
MAX_TITLE = 120
MAX_TEXT = 2000
MAX_TAGS = 10
MAX_TAG = 40

# Маркер «поле не задано» при обновлении: None не подходит — им можно было бы очистить поле.
UNSET = object()


class NoteError(ValueError):
    """Операция с заметкой невозможна: плохие данные или заметка не найдена."""


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())


class NoteStore:
    """Заметки всех устройств в одном файле; доступ из нескольких потоков сериализован."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.RLock()
        self._data: dict[str, dict[str, dict[str, Any]]] = {}
        self._loaded = False

    def list(self, client_id: str, tag: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            notes = list(self._client(client_id).values())
        if tag:
            wanted = tag.strip().lower()
            notes = [note for note in notes if wanted in note["tags"]]
        return sorted(notes, key=lambda note: note["updated_at"], reverse=True)

    def count(self, client_id: str, tag: str | None = None) -> int:
        return len(self.list(client_id, tag))

    def get(self, client_id: str, note_id: str) -> dict[str, Any] | None:
        with self._lock:
            note = self._client(client_id).get(note_id)
            return dict(note) if note else None

    def create(self, client_id: str, title: str, text: str, tags: list[str]) -> dict[str, Any]:
        title, text, tags = _checked(title, text, tags)
        with self._lock:
            notes = self._client(client_id)
            if len(notes) >= MAX_NOTES_PER_CLIENT:
                raise NoteError(f"У устройства уже {MAX_NOTES_PER_CLIENT} заметок — лимит исчерпан")
            stamp = _now()
            note = {"id": "n-" + uuid.uuid4().hex[:10], "title": title, "text": text, "tags": tags,
                    "created_at": stamp, "updated_at": stamp}
            notes[note["id"]] = note
            self._save()
            return dict(note)

    def update(self, client_id: str, note_id: str, *, title: str | None = None,
               text: Any = UNSET, tags: list[str] | None = None) -> dict[str, Any]:
        """Меняет только переданные поля; заметка должна существовать."""
        with self._lock:
            note = self._client(client_id).get(note_id)
            if note is None:
                raise NoteError(f"Заметка {note_id} не найдена")
            if title is None and text is UNSET and tags is None:
                raise NoteError("Нечего менять: не задано ни одно поле")
            new_title, new_text, new_tags = _checked(
                title if title is not None else note["title"],
                note["text"] if text is UNSET else str(text),
                tags if tags is not None else note["tags"])
            note.update(title=new_title, text=new_text, tags=new_tags, updated_at=_now())
            self._save()
            return dict(note)

    def delete(self, client_id: str, note_id: str) -> dict[str, Any]:
        with self._lock:
            notes = self._client(client_id)
            note = notes.pop(note_id, None)
            if note is None:
                raise NoteError(f"Заметка {note_id} не найдена")
            self._save()
            return dict(note)

    def _client(self, client_id: str) -> dict[str, dict[str, Any]]:
        self._load()
        return self._data.setdefault(client_id, {})

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._data = {}
            return
        self._data = raw if isinstance(raw, dict) else {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self._data, ensure_ascii=False, indent=1), encoding="utf-8")
        # Замена вместо записи поверх: файл не окажется наполовину пустым при сбое посреди записи.
        os.replace(temporary, self.path)


def _checked(title: str, text: str, tags: list[str]) -> tuple[str, str, list[str]]:
    title = title.strip()
    text = text.strip()
    if not title:
        raise NoteError("У заметки должен быть заголовок")
    if len(title) > MAX_TITLE:
        raise NoteError(f"Заголовок длиннее {MAX_TITLE} символов")
    if not text:
        raise NoteError("Текст заметки пуст")
    if len(text) > MAX_TEXT:
        raise NoteError(f"Текст заметки длиннее {MAX_TEXT} символов")
    cleaned: list[str] = []
    for tag in tags:
        tag = tag.strip().lower()
        if not tag:
            continue
        if len(tag) > MAX_TAG:
            raise NoteError(f"Тег длиннее {MAX_TAG} символов: {tag[:MAX_TAG]}…")
        if tag not in cleaned:
            cleaned.append(tag)
    if len(cleaned) > MAX_TAGS:
        raise NoteError(f"Больше {MAX_TAGS} тегов")
    return title, text, cleaned
