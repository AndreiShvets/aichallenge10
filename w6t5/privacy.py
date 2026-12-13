"""Признаки приватности: то, что не должно покидать устройство.

Два независимых механизма, и сознательно в двух местах:
  - sensitive_reasons — шаблоны секретов и личных данных в самом тексте запроса;
  - PrivateGuard.leak_reasons — слова, которые встречаются только в приватных заметках.
Первым пользуется маршрутизатор в клиенте, вторым — сервер-шлюз перед отправкой в облако:
даже если клиент ошибётся, приватный текст не уйдёт.
"""

from __future__ import annotations

import re

from retrieval import Chunk, tokenize

# Электронная почта, телефон, номер карты, ключ вида sk-…, серия и номер паспорта.
SENSITIVE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("электронная почта", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("телефон", re.compile(r"(?<!\d)(?:\+7|8)[\s\-()]*\(?\d{3}\)?[\s\-]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}(?!\d)")),
    ("номер карты", re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")),
    ("ключ или токен", re.compile(r"\b(?:sk|pk|token|api)[-_][A-Za-z0-9_\-]{16,}\b|\bAKIA[0-9A-Z]{16}\b"
                                  r"|\bAIza[0-9A-Za-z_\-]{30,}\b")),
    ("паспорт", re.compile(r"(?<!\d)\d{4}\s\d{6}(?!\d)")),
)
# Слово короче четырёх букв слишком часто встречается в обычном тексте, чтобы служить признаком.
MIN_TERM_LENGTH = 4
# Одно совпавшее слово может оказаться случайным; два разных — уже текст из приватной заметки.
MIN_PRIVATE_TERMS = 2
# Для узнавания приватного вопроса хватает приставки слова: «стоматолога» и «стоматолог» — одно слово.
# Шесть букв, а не пять: пятибуквенная «отдел» ловила «отделяется» из-за «отделом» в заметках о паспорте.
PRIVATE_PREFIX_LENGTH = 6
MIN_QUESTION_WORD = 5


def sensitive_reasons(text: str) -> list[str]:
    """Какие шаблоны личных данных или секретов есть в тексте."""
    return [name for name, pattern in SENSITIVE_PATTERNS if pattern.search(text)]


def _terms(text: str) -> set[str]:
    return {token.lower() for token in tokenize(text) if len(token) >= MIN_TERM_LENGTH}


def private_prefixes(private_chunks: list[Chunk], public_chunks: list[Chunk]) -> set[str]:
    """Приставки слов, которые есть только в приватных заметках: по ним вопрос узнают как приватный.

    Векторное сходство здесь не помогает: у личного вопроса «когда приём у стоматолога» оно 0,71,
    а у общего про палиндром — 0,75. А вот «стоматолог» встречается только в заметках.
    """
    public = set()
    for chunk in public_chunks:
        public |= _terms(chunk.source) | _terms(chunk.section) | _terms(chunk.text)
    private = set()
    for chunk in private_chunks:
        private |= _terms(chunk.source) | _terms(chunk.section) | _terms(chunk.text)
    return {term[:PRIVATE_PREFIX_LENGTH] for term in private - public
            if len(term) >= MIN_QUESTION_WORD and not term.isdigit()}


def private_words(text: str, prefixes: set[str]) -> list[str]:
    """Слова текста, начинающиеся так же, как слова из приватных заметок."""
    found = []
    for token in tokenize(text):
        word = token.lower()
        if len(word) >= MIN_QUESTION_WORD and word[:PRIVATE_PREFIX_LENGTH] in prefixes and word not in found:
            found.append(word)
    return found


class PrivateGuard:
    """Не пускает в облако текст с секретами и словами, которые есть только в приватных заметках."""

    def __init__(self, private_chunks: list[Chunk], public_chunks: list[Chunk]) -> None:
        public = set()
        for chunk in public_chunks:
            public |= _terms(chunk.source) | _terms(chunk.section) | _terms(chunk.text)
        private = set()
        for chunk in private_chunks:
            private |= _terms(chunk.source) | _terms(chunk.section) | _terms(chunk.text)
        self.private_terms = private - public

    def leak_reasons(self, text: str) -> list[str]:
        """Причины не пускать текст в облако; пусто — можно отправлять."""
        reasons = list(sensitive_reasons(text))
        found = sorted(term for term in self.private_terms if re.search(rf"(?<![\w-]){re.escape(term)}(?!\w)", text.lower()))
        if len(found) >= MIN_PRIVATE_TERMS:
            reasons.append("слова из приватных заметок: " + ", ".join(found[:5]))
        return reasons
