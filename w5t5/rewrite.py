"""Восстановление полного вопроса из истории диалога.

Поиск по реплике «а какой у него порт?» бесполезен: в ней нет предмета. Модель
переписывает реплику в самостоятельный вопрос, и уже он уходит в эмбеддинги и BM25.
"""

from __future__ import annotations

from dataclasses import dataclass

from gigachat_client import GigaChatClient

REWRITE_MAX_TOKENS = 200
HISTORY_TURNS = 4

BASE = "base"
TASK = "task"

REWRITE_PROMPT = (
    "Реплика пользователя относится к одному из двух видов:\n"
    "task — только если спрашивают о самом диалоге или о задаче: её цель, ограничения, что уже "
    "уточнено, на каком этапе, что мы решили, что обсуждали. Примеры: «напомни цель», "
    "«какие у нас ограничения?», «что мы уже уточнили?».\n"
    "base — всё остальное, включая вопросы о системе, даже если в них есть «в проде», «если», «как "
    "запустить», «где лежит». Примеры: «как запустить сервер?», «что будет, если сервер не отвечает?», "
    "«а в проде так же?», «сколько шагов агент делает за запрос?».\n"
    "Вопрос о системе не становится task оттого, что в нём упомянута цель или задача.\n"
    "Ответь в два строки:\n"
    "КЛАСС: base или task\n"
    "ВОПРОС: самостоятельная формулировка реплики; если предмет назван только в истории, подставь его. "
    "Для task напиши реплику как есть.\n"
    "Термины и имена из истории копируй дословно, не заменяй их общими словами.\n"
    "Пример для base: история «Что делает функция load_config?», реплика «а где она читает файл?» → «Где функция load_config читает файл?».\n\n"
    "История диалога:\n{history}\n\n"
    "Реплика: {message}"
)


def format_history(turns: list[dict[str, str]]) -> str:
    if not turns:
        return "(истории нет)"
    return "\n".join(f"Пользователь: {turn['user']}\nАссистент: {turn['answer']}" for turn in turns)


@dataclass(frozen=True)
class Rewritten:
    kind: str
    question: str
    tokens: int


def parse_rewrite(text: str, message: str) -> tuple[str, str]:
    """Разбирает ответ модели. Непонятный ответ — базовый вопрос с исходной репликой."""
    kind, question = BASE, message
    for line in text.splitlines():
        label, _, value = line.partition(":")
        if label.strip().upper() == "КЛАСС":
            kind = value.strip().lower()
        elif label.strip().upper() == "ВОПРОС":
            question = value.strip().strip("«»\"") or message
    if kind not in (BASE, TASK):
        kind = BASE
    return kind, question


def rewrite_question(
    client: GigaChatClient,
    token: str,
    model: str,
    turns: list[dict[str, str]],
    message: str,
) -> Rewritten:
    prompt = REWRITE_PROMPT.format(history=format_history(turns[-HISTORY_TURNS:]), message=message)
    response = client.chat(token, model, prompt, max_tokens=REWRITE_MAX_TOKENS)
    usage = response.get("usage") or {}
    tokens = int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0)
    text = (response.get("choices") or [{}])[0].get("message", {}).get("content")
    if not isinstance(text, str):
        return Rewritten(BASE, message, tokens)
    kind, question = parse_rewrite(text, message)
    return Rewritten(kind, question, tokens)
