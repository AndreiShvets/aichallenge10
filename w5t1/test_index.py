"""Офлайн-проверки: нарезка, метрики, индекс и поиск без Ollama и без сети.

Эмбеддинги заменяются заглушкой, которая возвращает вектор по словам запроса.
Так проверяется путь данных, а не качество модели.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import main
from chunking import (
    FIXED_OVERLAP, FIXED_SIZE, MAX_STRUCTURAL_SIZE, STRATEGY_FIXED, STRATEGY_STRUCTURE,
    chunk_fixed, chunk_structure,
)
from compare import compare
from corpus import Document, load_corpus
from index import build_index, cosine, load_index, save_index, search
from ollama_client import OllamaClient, OllamaError

MARKDOWN = """# Заголовок файла

Первый абзац о поиске.

## Раздел А

Текст раздела А.

| колонка | значение |
|---|---|
| a | 1 |
| b | 2 |
"""

PYTHON = '''import os


def first(value: int) -> int:
    """Первая функция."""
    return value + 1


class Holder:
    def method(self) -> None:
        pass
'''


class FakeOllama(OllamaClient):
    """Вектор из 4 чисел: частоты букв «а», «о», «е», «и» в тексте. Детерминирован."""

    def __init__(self) -> None:
        super().__init__(model="fake")
        self.calls = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [[float(text.count(letter)) for letter in "аоеи"] for text in texts]


class ChunkingTest(unittest.TestCase):
    def test_fixed_chunks_have_limit_and_overlap(self) -> None:
        document = Document("doc.md", "markdown", "x" * (FIXED_SIZE * 3))
        chunks = chunk_fixed(document)
        self.assertTrue(all(len(chunk.text) <= FIXED_SIZE for chunk in chunks))
        step = FIXED_SIZE - FIXED_OVERLAP
        self.assertEqual(len(chunks), (len(document.text) - FIXED_SIZE) // step + 2)

    def test_markdown_structure_keeps_heading_with_its_text(self) -> None:
        chunks = chunk_structure(Document("doc.md", "markdown", MARKDOWN))
        section = next(chunk for chunk in chunks if chunk.section == "Раздел А")
        self.assertTrue(section.text.startswith("## Раздел А"))
        self.assertIn("Текст раздела А.", section.text)

    def test_python_structure_keeps_each_definition_whole(self) -> None:
        chunks = chunk_structure(Document("code.py", "python", PYTHON))
        names = {chunk.section for chunk in chunks}
        self.assertTrue({"first", "Holder"} <= names)
        first = next(chunk for chunk in chunks if chunk.section == "first")
        self.assertTrue(first.text.startswith("def first"))
        self.assertIn("return value + 1", first.text)

    def test_python_module_level_code_is_not_lost(self) -> None:
        chunks = chunk_structure(Document("code.py", "python", PYTHON))
        self.assertTrue(any("import os" in chunk.text for chunk in chunks))
        self.assertTrue(any("MAX_STEPS = 8" in chunk.text for chunk in chunk_structure(
            Document("main.py", "python", "import os\n\nMAX_STEPS = 8\n\n\ndef run():\n    return 1\n"))))

    def test_long_section_is_split_by_paragraphs(self) -> None:
        paragraph = "слово " * 100
        body = "\n\n".join([paragraph] * 12)
        chunks = chunk_structure(Document("long.md", "markdown", f"# Big\n\n{body}"))
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk.text) <= MAX_STRUCTURAL_SIZE + len(paragraph) for chunk in chunks))

    def test_chunk_ids_are_unique_within_strategy(self) -> None:
        documents = [Document("a.md", "markdown", MARKDOWN), Document("b.py", "python", PYTHON)]
        for chunker in (chunk_fixed, chunk_structure):
            ids = [chunk.chunk_id for document in documents for chunk in chunker(document)]
            self.assertEqual(len(ids), len(set(ids)))

    def test_metadata_is_present_on_every_chunk(self) -> None:
        for chunk in chunk_structure(Document("a.md", "markdown", MARKDOWN)):
            self.assertEqual(chunk.source, "a.md")
            self.assertTrue(chunk.title)
            self.assertTrue(chunk.chunk_id.startswith("structure:"))


class MetricsTest(unittest.TestCase):
    def test_fixed_chunking_breaks_python_function(self) -> None:
        document = Document("code.py", "python", PYTHON * 4)
        stats = compare([document], chunk_fixed(document), STRATEGY_FIXED, FIXED_SIZE)
        self.assertGreater(stats.function_breaks, 0)

    def test_structure_chunking_does_not_break_python_functions(self) -> None:
        document = Document("code.py", "python", PYTHON)
        stats = compare([document], chunk_structure(document), STRATEGY_STRUCTURE, MAX_STRUCTURAL_SIZE)
        self.assertEqual(stats.function_breaks, 0)
        self.assertEqual(stats.no_signature, 0)

    def test_table_split_by_fixed_size_is_counted(self) -> None:
        table = "| колонка | значение |\n|---|---|\n" + "| строка | 1 |\n" * 60
        document = Document("t.md", "markdown", table)
        chunks = chunk_fixed(document)
        self.assertGreater(len(chunks), 1)
        stats = compare([document], chunks, STRATEGY_FIXED, FIXED_SIZE)
        self.assertGreater(stats.table_breaks, 0)

    def test_counts_match_chunk_list(self) -> None:
        document = Document("a.md", "markdown", MARKDOWN)
        chunks = chunk_structure(document)
        self.assertEqual(compare([document], chunks, STRATEGY_STRUCTURE, MAX_STRUCTURAL_SIZE).count, len(chunks))

    def test_corpus_loads_markdown_and_one_python_project(self) -> None:
        documents = load_corpus()
        kinds = {document.kind for document in documents}
        self.assertEqual(kinds, {"markdown", "python"})
        self.assertTrue(all(document.source.startswith("w4t5/") for document in documents if document.kind == "python"))


class IndexTest(unittest.TestCase):
    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.directory = Path(self._dir.name)

    def test_index_round_trip_keeps_metadata_and_vectors(self) -> None:
        chunks = chunk_structure(Document("a.md", "markdown", MARKDOWN))
        index = build_index(chunks, STRATEGY_STRUCTURE, FakeOllama())
        save_index(index, self.directory)
        loaded = load_index(STRATEGY_STRUCTURE, self.directory)
        self.assertEqual(len(loaded.entries), len(chunks))
        self.assertEqual(loaded.entries[0].chunk, chunks[0])
        self.assertEqual(len(loaded.entries[0].vector), 4)

    def test_search_puts_closest_chunk_first(self) -> None:
        chunks = chunk_structure(Document("a.md", "markdown", MARKDOWN))
        index = build_index(chunks, STRATEGY_STRUCTURE, FakeOllama())
        query = FakeOllama().embed(["аоаоаоа"])[0]
        ranked = search(index, query, 3)
        self.assertEqual(len(ranked), min(3, len(chunks)))
        self.assertGreaterEqual(ranked[0][0], ranked[-1][0])

    def test_cosine_of_identical_vectors_is_one(self) -> None:
        self.assertAlmostEqual(cosine([1.0, 2.0], [1.0, 2.0]), 1.0)

    def test_cosine_of_zero_vector_is_zero(self) -> None:
        self.assertEqual(cosine([0.0, 0.0], [1.0, 2.0]), 0.0)


class ClientTest(unittest.TestCase):
    def test_unreachable_ollama_gives_clear_error(self) -> None:
        client = OllamaClient(base_url="http://127.0.0.1:9")
        with self.assertRaises(OllamaError) as context:
            client.embed(["тест"])
        self.assertIn("ollama serve", str(context.exception))

    def test_batches_are_split_and_order_kept(self) -> None:
        sent: list[list[str]] = []

        class Recording(OllamaClient):
            def _post(self, path: str, payload: dict) -> dict:
                sent.append(payload["input"])
                return {"embeddings": [[float(len(text))] for text in payload["input"]]}

        texts = ["а" * n for n in range(1, 41)]
        vectors = Recording().embed(texts)
        self.assertEqual(len(sent), 3)
        self.assertEqual(vectors, [[float(len(text))] for text in texts])


class CliTest(unittest.TestCase):
    def test_unknown_command_is_error(self) -> None:
        self.assertEqual(main.main(["bogus"]), 1)

    def test_unknown_flag_lists_available(self) -> None:
        with self.assertRaises(main.AppError) as context:
            main.parse_args(["search", "x", "--bogus", "1"])
        self.assertIn("--strategy", str(context.exception))

    def test_flag_value_forms(self) -> None:
        _, positional, options = main.parse_args(["search", "запрос", "--top=3", "--strategy", "fixed"])
        self.assertEqual(positional, ["запрос"])
        self.assertEqual(options, {"--top": "3", "--strategy": "fixed"})


if __name__ == "__main__":
    unittest.main()
