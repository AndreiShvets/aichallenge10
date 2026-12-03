"""Структурное сравнение двух нарезок: размеры, разрывы и чанки без контекста.

Разрывы считаются эвристиками по тексту, а не по разбору языка. Это оценка,
а не точный подсчёт: каждую эвристику описываем рядом с её кодом.
"""

from __future__ import annotations

import ast
import re
import statistics
from dataclasses import dataclass
from typing import Callable

from chunking import Chunk
from corpus import Document


@dataclass(frozen=True)
class StrategyStats:
    strategy: str
    count: int
    min_size: int
    median_size: float
    max_size: int
    over_limit: int
    sentence_breaks: int
    function_breaks: int
    table_breaks: int
    list_breaks: int
    no_heading: int
    no_signature: int


def compare(documents: list[Document], chunks: list[Chunk], strategy: str, limit: int) -> StrategyStats:
    sizes = [len(chunk.text) for chunk in chunks]
    return StrategyStats(
        strategy=strategy,
        count=len(chunks),
        min_size=min(sizes) if sizes else 0,
        median_size=statistics.median(sizes) if sizes else 0,
        max_size=max(sizes) if sizes else 0,
        over_limit=sum(1 for size in sizes if size > limit),
        sentence_breaks=_sentence_breaks(chunks),
        function_breaks=_function_breaks(chunks),
        table_breaks=_block_breaks(documents, chunks, _is_table_line),
        list_breaks=_block_breaks(documents, chunks, _is_list_line),
        no_heading=_no_heading(chunks),
        no_signature=_no_signature(chunks),
    )


def _sentence_breaks(chunks: list[Chunk]) -> int:
    """Проза обрывается на слове или запятой, а не на знаке конца предложения.

    Код не считаем: там обрыв строки — норма, а вред от него виден в function_breaks.
    """
    count = 0
    for chunk in chunks:
        if chunk.kind != "markdown":
            continue
        last = chunk.text.rstrip()[-1:]
        if last and (last.isalnum() or last == ","):
            count += 1
    return count


def _function_breaks(chunks: list[Chunk]) -> int:
    """Python-чанк, который не парсится как код: функция или класс разрезаны посередине."""
    count = 0
    for chunk in chunks:
        if chunk.kind != "python":
            continue
        try:
            ast.parse(chunk.text)
        except SyntaxError:
            count += 1
    return count


def _block_breaks(documents: list[Document], chunks: list[Chunk], is_line: Callable[[str], bool]) -> int:
    """Блок (таблица или список) разорван, если ни один чанк не содержит его целиком.

    Чанки — непрерывные куски текста документа, поэтому блок, целиком попавший
    в чанк, встречается в нём как подстрока. Позиции не нужны, а повторы строк
    (таблицы часто повторяют одну строку) на результат не влияют.
    """
    count = 0
    for document in documents:
        if document.kind != "markdown":
            continue
        texts = [chunk.text for chunk in chunks if chunk.source == document.source]
        for block in _blocks(document.text, is_line):
            if not any(block in text for text in texts):
                count += 1
    return count


def _no_heading(chunks: list[Chunk]) -> int:
    """Markdown-чанк без единой строки-заголовка: текст оторван от названия раздела.

    Вступление до первого заголовка тоже попадает сюда, это честно: у него нет раздела.
    """
    count = 0
    for chunk in chunks:
        if chunk.kind == "markdown" and not re.search(r"^#{1,6} ", chunk.text, re.MULTILINE):
            count += 1
    return count


def _no_signature(chunks: list[Chunk]) -> int:
    """Python-чанк начинается с тела функции, а не с def/class: сигнатуры нет."""
    count = 0
    for chunk in chunks:
        if chunk.kind != "python":
            continue
        first = next((line for line in chunk.text.splitlines() if line.strip()), "")
        if first[:1].isspace():
            count += 1
    return count


def _blocks(text: str, is_line: Callable[[str], bool]) -> list[str]:
    """Группы подряд идущих строк, подходящих под is_line, как готовый текст блока."""
    blocks: list[str] = []
    current: list[str] = []
    for line in text.splitlines():
        if is_line(line):
            current.append(line)
        elif current:
            blocks.append("\n".join(current))
            current = []
    if current:
        blocks.append("\n".join(current))
    return blocks


def _is_table_line(line: str) -> bool:
    return line.lstrip().startswith("|")


def _is_list_line(line: str) -> bool:
    return bool(re.match(r"^\s*([-*+]|\d+\.)\s", line))
