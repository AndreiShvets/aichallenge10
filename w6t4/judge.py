"""Проверка ответа по ключевым фактам: без второй модели и без ручной правки.

Ожидание — список групп. Ответ верен, если в каждой группе есть хотя бы один
вариант написания. Нормализация та же, что в w1t3: регистр, ё/е, дефисы, пробелы.
"""

from __future__ import annotations

import re
import unicodedata

NO_ANSWER_MARKERS = ("нет ответа", "не содержится", "не указано", "не нашёл", "не нашел", "нет согласованного")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower().replace("ё", "е")
    return re.sub(r"[\s\-‐‑–—]+", " ", text).strip()


def is_correct(answer: str, expected: list[list[str]]) -> bool:
    """Каждая группа фактов должна встретиться в тексте целым словом.

    Подстрока здесь ловит лишнее: «max» есть в «GigaChat-Max», «8» в «8765».
    Границы — не буква и не цифра, поэтому «0.7» и «8765» остаются целыми.
    """
    haystack = fold(answer)
    return all(any(_has_word(haystack, fold(variant)) for variant in group) for group in expected)


def fold(text: str) -> str:
    """Регистр и ё/е, но дефисы сохраняются: в «GigaChat-Max» дефис — часть имени."""
    return unicodedata.normalize("NFKC", text).lower().replace("ё", "е")


def _has_word(haystack: str, needle: str) -> bool:
    # Слева дефис — часть термина (GigaChat-Max). Справа дефис перед латиницей тоже часть термина,
    # а перед русской буквой — нет («8-й шаг» — число 8). Точка перед цифрой — не конец фразы.
    pattern = rf"(?<![\w-]){re.escape(needle)}(?![\w]|-[a-z]|\.\d)"
    return re.search(pattern, haystack) is not None


def says_no_answer(answer: str) -> bool:
    """Честный отказ «в фрагментах нет ответа» — не галлюцинация, а отдельный исход."""
    haystack = normalize(answer)
    return any(marker in haystack for marker in NO_ANSWER_MARKERS)


def is_answer_correct(answer: str, expected: list[list[str]]) -> bool:
    """Факты есть и модель не оговорилась, что ответа нет или источники спорят.

    Одна подстрока без оговорки не годится: модель может перечислить оба противоречивых
    значения, и ожидаемое число совпадёт случайно.
    """
    return is_correct(answer, expected) and not says_no_answer(answer)
