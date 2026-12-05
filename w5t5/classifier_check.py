"""Проверка классификатора реплик (base / task) на формулировках вне промпта и сценариев.

Каждый кейс: короткая история, реплика, ожидаемый класс и слова, которые должны
остаться в переписанном вопросе (проверка, что предмет не потерян).

Запуск: python3 classifier_check.py [--model GigaChat-Max]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import chat
from rewrite import BASE, TASK, rewrite_question


@dataclass(frozen=True)
class Case:
    history: list[dict[str, str]]
    message: str
    expected: str
    must_contain: tuple[str, ...] = ()


def turn(user: str, answer: str) -> dict[str, str]:
    return {"user": user, "answer": answer}


CASES: tuple[Case, ...] = (
    Case([turn("Как устроен поиск по базе в w5t3?", "Вектор плюс BM25 через RRF.")],
         "и сколько там кандидатов берётся перед слиянием?", BASE, ("w5t3",)),
    Case([turn("Что делает модуль retrieval.py в w5t1?", "Загружает чанки и считает косинус.")],
         "а где он берёт индекс?", BASE, ("retrieval",)),
    Case([turn("Какой транспорт у MCP-сервера в w4t2?", "HTTP, порт 8765.")],
         "а если на него придёт два запроса одновременно?", BASE, ("MCP",)),
    Case([turn("Давай соберём описание сервера chain.", "Хорошо, цель записана.")],
         "что у нас сейчас записано как ограничения?", TASK),
    Case([turn("Работаем над описанием w5t1.", "Понял.")],
         "на каком сейчас этапе наша задача?", TASK),
    Case([turn("Хочу понять индекс из w5t1.", "Понял."),
          turn("Какие там эмбеддинги?", "nomic-embed-text через Ollama.")],
         "почему для него выбрали именно эту модель?", BASE, ("nomic",)),
    Case([turn("Цель: понять RAG в w5t4.", "Записал."),
          turn("Что такое цитата в w5t4?", "Дословный фрагмент из чанка.")],
         "напомни, что мы договорились считать целью?", TASK),
    Case([turn("Как работает гейт релевантности в w5t4?", "Отдельный запрос да/нет.")],
         "а на вопросах-ловушках он не даёт сбоев?", BASE, ("гейт",)),
)


def check_case(client: chat.GigaChatClient, token: str, model: str, case: Case) -> tuple[bool, str]:
    rewritten = rewrite_question(client, token, model, case.history, case.message)
    kind_ok = rewritten.kind == case.expected
    words_ok = all(word.lower() in rewritten.question.lower() for word in case.must_contain)
    detail = f"{rewritten.kind} | {rewritten.question}"
    return kind_ok and words_ok, detail


def main(argv: list[str]) -> int:
    model = "GigaChat-Max"
    if len(argv) == 2 and argv[0] == "--model":
        model = argv[1]
    session = chat.open_session(chat.PROJECT_DIR / "state" / "classifier_check", model, gate=False)
    passed = 0
    for number, case in enumerate(CASES, start=1):
        ok, detail = check_case(session.client, session.token, model, case)
        passed += ok
        print(f"[{number}] {'OK  ' if ok else 'FAIL'} ожидалось {case.expected} | {case.message}")
        print(f"      {detail}")
    print(f"верно: {passed} из {len(CASES)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
