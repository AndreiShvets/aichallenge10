"""Проверка релевантности: есть ли в фрагментах ответ на вопрос.

Отдельный запрос к модели. Отвечает одним словом, чтобы разбор был однозначным.
Промпт задаёт правило «нет, если не видно прямо», потому что модель склонна
отвечать «да» из вежливости, даже когда ответа в тексте нет.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from llm import Backend, Completion, complete
from retrieval import Chunk

RELEVANCE_MAX_TOKENS = 5
# Выбран на 15 примерах: минимум ложных «да» при полном формате ответа.
RELEVANCE_VARIANT = "named_fact"
YES = "да"
NO = "нет"

PROMPTS: dict[str, str] = {
    "basic": (
        "Вопрос: {question}\n\nФрагменты:\n{fragments}\n\n"
        "Есть ли в фрагментах ответ на вопрос? Ответь одним словом: да или нет."
    ),
    "strict": (
        "Ты проверяешь, содержат ли фрагменты ответ на вопрос. "
        "Ответ «да» допустим только если фрагмент прямо называет нужный факт "
        "(имя, число, команду, порт, версию, определение). Если фрагменты лишь "
        "про близкую тему, но нужного факта в них нет, ответ «нет». "
        "Не угадывай и не додумывай.\n\n"
        "Вопрос: {question}\n\nФрагменты:\n{fragments}\n\n"
        "Ответь одним словом: да или нет."
    ),
    "named_fact": (
        "Проверь, содержат ли фрагменты точный ответ на вопрос. Ответ «да» только если "
        "во фрагментах есть конкретный факт, который отвечает именно на этот вопрос: "
        "назван тот самый объект, о котором спрашивают, и указано нужное значение. "
        "Если во фрагментах говорится о похожем, но другом объекте, или значение не "
        "указано, ответ «нет». Общая тема вопроса не считается ответом.\n\n"
        "Вопрос: {question}\n\nФрагменты:\n{fragments}\n\n"
        "Ответь одним словом: да или нет."
    ),
    "quote_first": (
        "Ты проверяешь, содержат ли фрагменты ответ на вопрос. Сначала найди в "
        "фрагментах точную строку, которая отвечает на вопрос. Если такой строки нет, "
        "ответ «нет». Сама строка не нужна, нужен только итог.\n\n"
        "Вопрос: {question}\n\nФрагменты:\n{fragments}\n\n"
        "Итог одним словом: да или нет."
    ),
}


def build_relevance_prompt(variant: str, question: str, chunks: list[Chunk]) -> str:
    fragments = "\n\n".join(f"[{chunk.source}]\n{chunk.text}" for chunk in chunks)
    return PROMPTS[variant].format(question=question, fragments=fragments)


def parse_verdict(text: str) -> bool | None:
    """True — ответ есть, False — нет, None — модель ответила не одним словом.

    Длинный ответ не угадываем по первому слову: «да» в начале пояснения ничего не значит.
    """
    word = text.strip().lower().strip(".!,«»\"' ")
    if word == YES:
        return True
    if word == NO:
        return False
    return None


def is_relevant(backend: Backend, variant: str, question: str,
                chunks: list[Chunk]) -> tuple[bool | None, str, Completion]:
    """Вердикт гейта, сырой ответ и цена запроса (время и токены идут в общий итог примера)."""
    prompt = build_relevance_prompt(variant, question, chunks)
    # Слово «да» или «нет»: короткий вывод, без схемы — гейт не должен рассуждать.
    gate = dataclasses.replace(backend, max_tokens=RELEVANCE_MAX_TOKENS)
    result = complete(gate, prompt, None)
    return parse_verdict(result.text), result.text, result
