"""RAG с обязательными источниками и цитатами.

Ответ и цитаты получаем двумя запросами: в одном запросе модель смешивает
формулировку ответа с выдержками, и цитаты начинают «подгоняться» под ответ.
Во втором запросе цитаты берутся только из фрагментов, и их можно проверить
дословно по исходному чанку.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from gigachat_client import GigaChatClient
from relevance import RELEVANCE_VARIANT, is_relevant
from retrieval import Chunk

ANSWER_MAX_TOKENS = 1000
QUOTES_MAX_TOKENS = 800
NO_ANSWER_PHRASE = "В фрагментах нет ответа"
# Фраза из правила «не знаю»: ассистент и признаёт незнание, и просит уточнить.
DONT_KNOW_REPLY = "Не знаю: в базе нет ответа на этот вопрос. Уточните, пожалуйста, что именно вы ищете."


class RagError(RuntimeError):
    """Ошибка ответа модели: нет текста или сломан JSON цитат."""


@dataclass(frozen=True)
class Quote:
    source: str
    section: str
    chunk_id: str
    quote: str


@dataclass(frozen=True)
class Answer:
    text: str
    quotes: list[Quote]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    refused: bool = False
    raw_quotes: str = field(default="", repr=False)
    gate_verdict: str = "off"
    gate_raw: str = field(default="", repr=False)


def build_fragments(chunks: list[Chunk]) -> str:
    """Фрагменты с идентификатором: модель должна вернуть его в цитате."""
    return "\n\n".join(
        f"[chunk_id: {chunk.chunk_id} | источник: {chunk.source} | раздел: {chunk.section or '—'}]\n{chunk.text}"
        for chunk in chunks
    )


def build_task_prompt(question: str, memory: str) -> str:
    """Вопрос о задаче и диалоге: отвечаем по памяти, без фрагментов."""
    return (
        "Ответь на вопрос о задаче по её памяти ниже: цель, ограничения, что уже уточнено. "
        "Если в памяти нет нужного, скажи об этом прямо. "
        f"Память задачи:\n{memory}\n\n"
        f"Вопрос: {question}"
    )


def build_answer_prompt(question: str, chunks: list[Chunk], memory: str = "") -> str:
    task = f"Память задачи (учитывай цель и ограничения, но факты берёт только из фрагментов):\n{memory}\n\n" if memory else ""
    return (
        task
        + "Ответь на вопрос, опираясь только на фрагменты ниже. "
        f"Если в фрагментах ответа нет, напиши ровно: «{NO_ANSWER_PHRASE}». "
        "Не используй знания из других источников.\n\n"
        f"Фрагменты:\n{build_fragments(chunks)}\n\n"
        f"Вопрос: {question}"
    )


def build_quotes_prompt(question: str, answer: str, chunks: list[Chunk]) -> str:
    return (
        "Ниже вопрос, ответ и фрагменты документов. Выбери 1–3 фрагмента, на которых "
        "основан ответ. В поле quote скопируй дословно кусок текста из фрагмента, "
        "без изменений и без многоточий. Верни только JSON-массив вида "
        '[{"chunk_id": "...", "source": "...", "section": "...", "quote": "..."}]. '
        "Если ответ не подтверждается фрагментами, верни пустой массив [].\n\n"
        f"Фрагменты:\n{build_fragments(chunks)}\n\n"
        f"Вопрос: {question}\nОтвет: {answer}"
    )


def is_refusal(answer_text: str) -> bool:
    return NO_ANSWER_PHRASE.lower() in answer_text.lower()


def _message_text(response: dict[str, Any]) -> tuple[str, dict[str, Any], str]:
    choice = (response.get("choices") or [{}])[0]
    text = (choice.get("message") or {}).get("content")
    if not isinstance(text, str):
        raise RagError(f"В ответе нет текста: {str(response)[:200]}")
    return text.strip(), response.get("usage") or {}, str(choice.get("finish_reason") or "")


def _tokens(usage: dict[str, Any]) -> tuple[int, int]:
    return int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)


def parse_quotes_or_empty(raw: str) -> list[Quote]:
    """Битый JSON цитат не должен ронять ответ: ответ остаётся, цитат нет, и вывод это покажет."""
    try:
        return parse_quotes(raw)
    except RagError:
        return []


def parse_quotes(raw: str) -> list[Quote]:
    """Разбирает JSON-массив цитат. Обёртку ```json``` убираем, остальное — ошибка модели."""
    body = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
    try:
        items = json.loads(body)
    except json.JSONDecodeError as exc:
        raise RagError(f"Цитаты не JSON: {exc}") from exc
    if not isinstance(items, list):
        raise RagError("Цитаты: ожидался JSON-массив")
    quotes: list[Quote] = []
    for item in items:
        if not isinstance(item, dict):
            raise RagError("Цитата не объект")
        quotes.append(Quote(
            source=str(item.get("source") or ""),
            section=str(item.get("section") or ""),
            chunk_id=str(item.get("chunk_id") or ""),
            quote=str(item.get("quote") or ""),
        ))
    return quotes


def answer_from_memory(client: GigaChatClient, token: str, model: str, question: str, memory: str) -> Answer:
    response = client.chat(token, model, build_task_prompt(question, memory), max_tokens=ANSWER_MAX_TOKENS)
    text, usage, _ = _message_text(response)
    prompt_tokens, completion_tokens = _tokens(usage)
    return Answer(text, [], prompt_tokens, completion_tokens, refused=False, gate_verdict="off", gate_raw="")


def ask(
    client: GigaChatClient,
    token: str,
    model: str,
    question: str,
    chunks: list[Chunk],
    relevance_gate: bool = False,
    memory: str = "",
) -> Answer:
    """Ответ и цитаты. Если ответа нет в фрагментах, цитат не запрашиваем.

    relevance_gate: сначала отдельный запрос «есть ли ответ»; нет — отказ без генерации.
    """
    gate_verdict = "off"
    gate_raw = ""
    gate_prompt = gate_completion = 0
    if relevance_gate:
        has_answer, gate_raw, gate_prompt, gate_completion = is_relevant(
            client, token, model, RELEVANCE_VARIANT, question, chunks,
        )
        gate_verdict = {True: "yes", False: "no", None: "bad_format"}[has_answer]
        if has_answer is not True:
            return Answer(DONT_KNOW_REPLY, [], gate_prompt, gate_completion, refused=True,
                          gate_verdict=gate_verdict, gate_raw=gate_raw)
    answer_response = client.chat(
        token, model, build_answer_prompt(question, chunks, memory), max_tokens=ANSWER_MAX_TOKENS,
    )
    answer_text, usage, _ = _message_text(answer_response)
    prompt_tokens, completion_tokens = _tokens(usage)
    if is_refusal(answer_text):
        return Answer(DONT_KNOW_REPLY, [], prompt_tokens + gate_prompt, completion_tokens + gate_completion,
                      refused=True, gate_verdict=gate_verdict, gate_raw=gate_raw)
    quotes_response = client.chat(
        token, model, build_quotes_prompt(question, answer_text, chunks), max_tokens=QUOTES_MAX_TOKENS,
    )
    quotes_text, quotes_usage, _ = _message_text(quotes_response)
    q_prompt, q_completion = _tokens(quotes_usage)
    return Answer(
        text=answer_text,
        quotes=parse_quotes_or_empty(quotes_text),
        prompt_tokens=prompt_tokens + q_prompt + gate_prompt,
        completion_tokens=completion_tokens + q_completion + gate_completion,
        raw_quotes=quotes_text,
        gate_verdict=gate_verdict,
        gate_raw=gate_raw,
    )
