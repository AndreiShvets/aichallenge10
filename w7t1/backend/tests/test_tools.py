"""Инструменты: схемы, проверка аргументов, исполнители и честные ошибки."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from notes import NoteStore  # noqa: E402
from retrieval import Chunk  # noqa: E402
from tools import ASK_USER, TOOLS, Course, ToolContext, ToolRegistry, validate_arguments  # noqa: E402

CHUNKS = [
    Chunk("a:1", "w4t5/README.md", "w4t5 — оркестрация MCP", "Порт трекера 8799.", [1.0, 0.0]),
    Chunk("a:2", "w4t5/README.md", "Серверы", "chain слушает 8765.", [1.0, 0.1]),
    Chunk("a:3", "w4t5/registry.py", "class Registry", "route(name)", [0.9, 0.2]),
    Chunk("b:1", "w1t2/README.md", "w1t2 — запрос к GigaChat или шлюзу Veai", "Провайдеры: GigaChat и Veai.", [0.0, 1.0]),
    Chunk("c:1", "README.md", "Задачи", "| w1t1 | Авторизация |", [0.5, 0.5]),
]


class RegistryTest(unittest.TestCase):
    def test_schemas_for_model_and_description_for_api(self) -> None:
        registry = ToolRegistry(TOOLS)
        schemas = registry.schemas()
        self.assertEqual([item["name"] for item in schemas][-1], ASK_USER["name"])
        described = registry.describe()
        self.assertEqual({item["name"] for item in described}, {item["name"] for item in schemas})
        self.assertEqual(sorted(item["name"] for item in described if item["mutating"]),
                         ["create_note", "delete_note", "update_note"])
        for item in described:
            # Клиентам схема уходит JSON-строкой: свободный объект генераторы типизируют как Any.
            self.assertEqual(json.loads(item["parameters"])["type"], "object", item["name"])
        for schema in schemas:
            self.assertEqual(set(schema), {"name", "description", "parameters"}, schema["name"])
            self.assertEqual(schema["parameters"]["type"], "object")

    def test_argument_validation_follows_the_schema(self) -> None:
        registry = ToolRegistry(TOOLS)
        self.assertIsNone(registry.check("create_note", {"title": "Т", "text": "текст", "tags": ["a"]}))
        self.assertIn("нужен аргумент text", registry.check("create_note", {"title": "Т"}) or "")
        self.assertIn("должен быть array", registry.check("create_note", {"title": "Т", "text": "x", "tags": "a"}) or "")
        self.assertIn("должен быть integer", registry.check("list_tasks", {"week": "три"}) or "")
        self.assertIn("должен быть integer", registry.check("list_tasks", {"week": True}) or "")
        self.assertIn("нет аргумента color", registry.check("create_note", {"title": "Т", "text": "x", "color": "red"}) or "")
        self.assertIn("Инструмента nope нет", registry.check("nope", {}) or "")
        self.assertIsNone(validate_arguments({"week": 3}, TOOLS[1].parameters, "list_tasks"))


class CourseTest(unittest.TestCase):
    def test_tasks_titles_and_counts(self) -> None:
        course = Course(CHUNKS)
        tasks = course.tasks()
        self.assertEqual([task["task"] for task in tasks], ["w1t2", "w4t5"])
        self.assertEqual(course.tasks(4)[0]["title"], "w4t5 — оркестрация MCP")
        self.assertEqual(course.task("w4t5")["fragments"], 3)  # README и код
        self.assertEqual(course.task("w4t5")["documents"], ["w4t5/README.md", "w4t5/registry.py"])
        self.assertIsNone(course.task("w1t1"))  # без своего README задания в индексе нет
        self.assertEqual(course.count(None), 4)
        self.assertEqual(course.count("w1t2"), 1)


class ExecutorsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.notes = NoteStore(Path(tempfile.mkdtemp()) / "notes.json")
        self.course = Course(CHUNKS)
        self.ctx = ToolContext("device-a", self.notes, self.course, lambda query: CHUNKS[:2])
        self.registry = ToolRegistry(TOOLS)

    def test_search_returns_fragments_and_sources(self) -> None:
        result = self.registry.execute("search_course", {"query": "порт трекера"}, self.ctx)
        self.assertTrue(result.ok)
        self.assertEqual([fragment["source"] for fragment in result.data["fragments"]], ["w4t5/README.md"] * 2)
        self.assertEqual(result.sources[0]["quote"], "Порт трекера 8799.")
        self.assertIs(result.sources[0]["verified"], True)
        self.assertEqual(result.summary, "найдено фрагментов: 2")

    def test_course_tools(self) -> None:
        listed = self.registry.execute("list_tasks", {"week": 4}, self.ctx)
        self.assertEqual([task["task"] for task in listed.data["tasks"]], ["w4t5"])
        self.assertEqual(listed.summary, "заданий в неделя 4: 1")
        task = self.registry.execute("get_task", {"task": "W4T5"}, self.ctx)
        self.assertEqual(task.data["title"], "w4t5 — оркестрация MCP")
        self.assertEqual(self.registry.execute("count_fragments", {}, self.ctx).data, {"task": "весь курс", "fragments": 4})
        self.assertEqual(self.registry.execute("count_fragments", {"task": "w4t5"}, self.ctx).data["fragments"], 3)
        for name, args in (("get_task", {"task": "w9t9"}), ("count_fragments", {"task": "w9t9"}),
                           ("list_tasks", {"week": 99})):
            result = self.registry.execute(name, args, self.ctx)
            self.assertFalse(result.ok, name)
            self.assertIn("error", result.data)

    def test_notes_tools_and_device_isolation(self) -> None:
        created = self.registry.execute("create_note", {"title": "Порты", "text": "8799 и 8765", "tags": ["w4t5"]}, self.ctx)
        self.assertTrue(created.ok)
        note_id = created.data["id"]
        listed = self.registry.execute("list_notes", {"tag": "w4t5"}, self.ctx)
        self.assertEqual((listed.data["total"], listed.data["notes"][0]["id"]), (1, note_id))
        other = ToolContext("device-b", self.notes, self.course, self.ctx.retrieve)
        self.assertEqual(self.registry.execute("list_notes", {}, other).data["total"], 0)
        self.assertEqual(self.registry.execute("get_note", {"id": note_id}, other).summary, f"Заметка {note_id} не найдена")
        updated = self.registry.execute("update_note", {"id": note_id, "text": "только 8799"}, self.ctx)
        self.assertEqual(updated.data["text"], "только 8799")
        deleted = self.registry.execute("delete_note", {"id": note_id}, self.ctx)
        self.assertEqual(deleted.summary, "заметка «Порты» удалена")
        self.assertFalse(self.registry.execute("delete_note", {"id": note_id}, self.ctx).ok)

    def test_storage_failure_is_reported_not_raised(self) -> None:
        def broken(*args: object, **kwargs: object) -> None:
            raise OSError("диск недоступен")
        self.notes.create = broken  # type: ignore[method-assign]
        result = self.registry.execute("create_note", {"title": "Т", "text": "текст"}, self.ctx)
        self.assertFalse(result.ok)
        self.assertIn("хранилище заметок недоступно", result.summary)

    def test_titles_for_confirmation(self) -> None:
        registry = ToolRegistry(TOOLS)
        self.assertEqual(registry.get("create_note").confirmation({"title": "Порты"}), "Создать заметку «Порты»")  # type: ignore[union-attr]
        self.assertEqual(registry.get("delete_note").confirmation({"id": "n-1"}), "Удалить заметку n-1")  # type: ignore[union-attr]
        self.assertEqual(registry.get("update_note").confirmation({"id": "n-1", "title": "Новое"}),  # type: ignore[union-attr]
                         "Изменить заметку «Новое» (n-1)")


if __name__ == "__main__":
    unittest.main()
