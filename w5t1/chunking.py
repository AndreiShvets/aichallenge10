"""Две стратегии нарезки: по фиксированному размеру и по структуре документа.

Фиксированная нарезка режет где придётся: это базовая линия, на которой видно,
что рвётся. Структурная режет по заголовкам Markdown и по def/class в Python,
а текст с контекстом (заголовок, сигнатура) сохраняет внутри чанка.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass

from corpus import Document

FIXED_SIZE = 600
FIXED_OVERLAP = 100
# Раздел длиннее лимита режется по абзацам. Абзац длиннее лимита (блок кода без
# пустых строк) целым не режем: это и видно в сравнении как «чанков больше лимита».
MAX_STRUCTURAL_SIZE = 1500

STRATEGY_FIXED = "fixed"
STRATEGY_STRUCTURE = "structure"


@dataclass(frozen=True)
class Chunk:
    """Кусок документа с метаданными, которые нужны и индексу, и сравнению."""

    chunk_id: str
    source: str
    title: str
    section: str
    kind: str
    strategy: str
    text: str


def chunk_fixed(document: Document) -> list[Chunk]:
    chunks: list[Chunk] = []
    step = FIXED_SIZE - FIXED_OVERLAP
    text = document.text
    for index, start in enumerate(range(0, max(len(text), 1), step)):
        piece = text[start:start + FIXED_SIZE]
        if not piece.strip():
            continue
        chunks.append(_chunk(document, STRATEGY_FIXED, index, _title(document), "", piece))
    return chunks


def chunk_structure(document: Document) -> list[Chunk]:
    if document.kind == "python":
        sections = _python_sections(document.text)
    else:
        sections = _markdown_sections(document.text)
    chunks: list[Chunk] = []
    for section, body in sections:
        for piece in _split_long(body):
            chunks.append(_chunk(document, STRATEGY_STRUCTURE, len(chunks), _title(document), section, piece))
    return chunks


def _chunk(document: Document, strategy: str, index: int, title: str, section: str, text: str) -> Chunk:
    stem = document.source.replace("/", "__").replace(".", "_")
    return Chunk(
        chunk_id=f"{strategy}:{stem}:{index}",
        source=document.source,
        title=title,
        section=section,
        kind=document.kind,
        strategy=strategy,
        # Срезаем только переводы строк: отступ первой строки говорит, что это тело функции, а не её сигнатура.
        text=text.strip("\n"),
    )


def _title(document: Document) -> str:
    for line in document.text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return document.source


def _markdown_sections(text: str) -> list[tuple[str, str]]:
    """Делит по заголовкам любого уровня; заголовок остаётся в начале своего раздела."""
    sections: list[tuple[str, str]] = []
    heading = ""
    buffer: list[str] = []
    for line in text.splitlines():
        if re.match(r"^#{1,6} ", line):
            if buffer:
                sections.append((heading, "\n".join(buffer)))
            heading = line.lstrip("#").strip()
            buffer = [line]
        else:
            buffer.append(line)
    if buffer:
        sections.append((heading, "\n".join(buffer)))
    return sections


def _python_sections(text: str) -> list[tuple[str, str]]:
    """Каждая функция и класс верхнего уровня целиком; остальной код модуля отдельным разделом.

    Константы, импорты и if __name__ нужны для ответов о модуле (порты, лимиты), поэтому
    не выбрасываются: они собираются в раздел module, строки в исходном порядке.
    """
    lines = text.splitlines()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return [("", text)]
    sections: list[tuple[str, str]] = []
    covered: set[int] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = min([node.lineno, *[d.lineno for d in node.decorator_list]])
            covered.update(range(start, node.end_lineno + 1))
            sections.append((node.name, "\n".join(lines[start - 1:node.end_lineno])))
    module_lines = [line for number, line in enumerate(lines, start=1) if number not in covered and line.strip()]
    if module_lines:
        sections.insert(0, ("module", "\n".join(module_lines)))
    return sections or [("", text)]


def _split_long(body: str) -> list[str]:
    """Раздел короче лимита остаётся целым; длинный режется по пустым строкам (абзацам)."""
    if len(body) <= MAX_STRUCTURAL_SIZE:
        return [body]
    pieces: list[str] = []
    current = ""
    for paragraph in re.split(r"\n\s*\n", body):
        if current and len(current) + len(paragraph) > MAX_STRUCTURAL_SIZE:
            pieces.append(current)
            current = paragraph
        else:
            current = f"{current}\n\n{paragraph}" if current else paragraph
    if current:
        pieces.append(current)
    return pieces
