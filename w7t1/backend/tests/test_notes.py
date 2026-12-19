"""Хранилище заметок: CRUD, изоляция устройств, пределы, сохранение между запусками."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import notes  # noqa: E402
from notes import MAX_TITLE, MAX_TEXT, NoteError, NoteStore  # noqa: E402

CLIENT = "device-a"
OTHER = "device-b"


class NoteStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self.path = Path(tempfile.mkdtemp()) / "data" / "notes.json"
        self.store = NoteStore(self.path)

    def test_create_get_list_count(self) -> None:
        first = self.store.create(CLIENT, "Порты w4t5", "Трекер — 8799, chain — 8765.", ["W4T5", "порты", "порты"])
        self.store.create(CLIENT, "Нарезка", "Окно 600, перекрытие 100.", ["w5t1"])
        self.assertEqual(self.store.count(CLIENT), 2)
        self.assertEqual(first["tags"], ["w4t5", "порты"])  # теги в нижнем регистре и без повторов
        self.assertEqual(self.store.get(CLIENT, first["id"])["text"], "Трекер — 8799, chain — 8765.")
        self.assertEqual([note["title"] for note in self.store.list(CLIENT, "порты")], ["Порты w4t5"])
        self.assertEqual(self.store.list(CLIENT, "нет-такого-тега"), [])

    def test_notes_are_isolated_per_device(self) -> None:
        self.store.create(CLIENT, "Только моё", "текст", [])
        self.assertEqual(self.store.list(OTHER), [])
        self.assertIsNone(self.store.get(OTHER, self.store.list(CLIENT)[0]["id"]))
        with self.assertRaises(NoteError):
            self.store.delete(OTHER, self.store.list(CLIENT)[0]["id"])

    def test_update_changes_only_given_fields(self) -> None:
        note = self.store.create(CLIENT, "Старый заголовок", "старый текст", ["a"])
        updated = self.store.update(CLIENT, note["id"], text="новый текст")
        self.assertEqual((updated["title"], updated["text"], updated["tags"]), ("Старый заголовок", "новый текст", ["a"]))
        self.assertEqual(self.store.update(CLIENT, note["id"], tags=["b", "c"])["tags"], ["b", "c"])
        with self.assertRaises(NoteError):
            self.store.update(CLIENT, note["id"])  # нечего менять
        with self.assertRaises(NoteError):
            self.store.update(CLIENT, "n-nope", text="x")

    def test_delete_and_missing(self) -> None:
        note = self.store.create(CLIENT, "Удалить", "текст", [])
        self.assertEqual(self.store.delete(CLIENT, note["id"])["id"], note["id"])
        self.assertEqual(self.store.count(CLIENT), 0)
        with self.assertRaises(NoteError):
            self.store.delete(CLIENT, note["id"])

    def test_limits(self) -> None:
        with self.assertRaises(NoteError):
            self.store.create(CLIENT, "x" * (MAX_TITLE + 1), "текст", [])
        with self.assertRaises(NoteError):
            self.store.create(CLIENT, "", "текст", [])
        with self.assertRaises(NoteError):
            self.store.create(CLIENT, "Заголовок", "   ", [])
        with self.assertRaises(NoteError):
            self.store.create(CLIENT, "Заголовок", "т" * (MAX_TEXT + 1), [])
        with self.assertRaises(NoteError):
            self.store.create(CLIENT, "Заголовок", "текст", ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k"])
        with patch.object(notes, "MAX_NOTES_PER_CLIENT", 2):
            self.store.create(CLIENT, "Первый", "1", [])
            self.store.create(CLIENT, "Второй", "2", [])
            with self.assertRaises(NoteError):
                self.store.create(CLIENT, "Третий", "3", [])

    def test_survives_restart_and_corruption(self) -> None:
        note = self.store.create(CLIENT, "Сохранить", "текст", [])
        self.assertEqual(NoteStore(self.path).get(CLIENT, note["id"])["title"], "Сохранить")
        self.path.write_text("{это не json", encoding="utf-8")
        self.assertEqual(NoteStore(self.path).list(CLIENT), [])
        self.path.write_text(json.dumps(["не", "словарь"]), encoding="utf-8")
        self.assertEqual(NoteStore(self.path).list(CLIENT), [])


if __name__ == "__main__":
    unittest.main()
