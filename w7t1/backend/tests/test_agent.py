"""Цикл агента на сценарной модели: инструменты, уточнение, подтверждение, отказы, лимиты."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import TEXT_CALL_NUDGE, Agent, AgentError, StubAgentModel  # noqa: E402
from llm import LlmError  # noqa: E402
from notes import NoteStore  # noqa: E402
from retrieval import Chunk  # noqa: E402
from tools import TOOLS, Course, ToolRegistry  # noqa: E402

CHUNKS = [
    Chunk("a:1", "w4t5/README.md", "w4t5 — оркестрация MCP", "Порт трекера 8799.", [1.0, 0.0]),
    Chunk("b:1", "w1t2/README.md", "w1t2 — запрос к GigaChat или шлюзу Veai", "Провайдеры: GigaChat и Veai.", [0.0, 1.0]),
]
DEVICE = "device-a"


class Scripted:
    """Модель по сценарию: ответы по порядку, последний повторяется; пишет, что ей показывали."""

    model = "scripted"

    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.seen: list[list[dict[str, Any]]] = []
        self.tools: list[str | None] = []
        self.schemas: list[list[dict[str, Any]]] = []

    def reply(self, messages: list[dict[str, Any]], functions: list[dict[str, Any]],
             tool: str | None = None) -> dict[str, Any]:
        self.seen.append([dict(item) for item in messages])
        self.tools.append(tool)
        self.schemas.append([dict(item) for item in functions])
        item = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(item, Exception):
            raise item
        return item


def call(name: str, **arguments: Any) -> dict[str, Any]:
    return {"role": "assistant", "content": "", "function_call": {"name": name, "arguments": arguments}}


def say(text: str) -> dict[str, Any]:
    return {"role": "assistant", "content": text}


def make_agent(model: Any, max_steps: int = 4, **options: Any) -> Agent:
    return Agent(model, ToolRegistry(TOOLS), NoteStore(Path(tempfile.mkdtemp()) / "notes.json"), Course(CHUNKS),
                 lambda query: CHUNKS[:1], max_steps, **options)


class AgentLoopTest(unittest.TestCase):
    def test_two_read_tools_in_a_row_then_answer(self) -> None:
        model = Scripted(call("list_tasks", week=4), call("count_fragments", task="w4t5"),
                         say("В неделе 4 одно задание, в нём 1 фрагмент."))
        agent = make_agent(model)
        result = agent.chat(DEVICE, "Что в неделе 4 и сколько там фрагментов?")
        self.assertEqual((result["status"], result["reply"], result["steps"]), ("answer", "В неделе 4 одно задание, в нём 1 фрагмент.", 3))
        self.assertEqual([(item["tool"], item["outcome"]) for item in result["tool_log"]],
                         [("list_tasks", "ok"), ("count_fragments", "ok")])
        # Модель видела результат первого инструмента, когда выбирала второй.
        self.assertEqual([item["role"] for item in model.seen[1][-2:]], ["assistant", "function"])
        self.assertEqual(result["sources"], [])

    def test_search_answer_carries_sources(self) -> None:
        result = make_agent(Scripted(call("search_course", query="порт трекера"), say("Трекер слушает 8799."))).chat(DEVICE, "порт трекера?")
        self.assertEqual(result["sources"][0]["source"], "w4t5/README.md")
        self.assertTrue(result["sources"][0]["verified"])
        self.assertEqual(result["tool_log"][0]["summary"], "найдено фрагментов: 1")

    def test_mutating_tool_waits_for_confirmation(self) -> None:
        model = Scripted(call("create_note", title="Порты", text="8799 и 8765", tags=["w4t5"]), say("Сохранил."))
        agent = make_agent(model)
        result = agent.chat(DEVICE, "Сохрани порты")
        self.assertEqual(result["status"], "confirm")
        self.assertEqual((result["pending"]["tool"], result["pending"]["title"]), ("create_note", "Создать заметку «Порты»"))
        self.assertEqual(result["tool_log"][0]["outcome"], "pending")
        self.assertEqual(agent.notes.count(DEVICE), 0)  # до подтверждения ничего не создано
        done = agent.confirm(DEVICE, result["conversation_id"], result["pending"]["id"], True)
        self.assertEqual((done["status"], done["reply"]), ("answer", "Сохранил."))
        self.assertEqual(agent.notes.count(DEVICE), 1)
        self.assertEqual(done["tool_log"], [{"tool": "create_note",
                                            "arguments": json.dumps({"title": "Порты", "text": "8799 и 8765", "tags": ["w4t5"]}, ensure_ascii=False),
                                            "outcome": "ok", "summary": "заметка «Порты» создана"}])
        with self.assertRaises(AgentError):  # заявка одноразовая
            agent.confirm(DEVICE, result["conversation_id"], result["pending"]["id"], True)

    def test_rejection_changes_nothing_and_the_model_learns_about_it(self) -> None:
        model = Scripted(call("delete_note", id="n-1"), say("Хорошо, не удаляю."))
        agent = make_agent(model)
        agent.notes.create(DEVICE, "Заметка", "текст", [])
        asked = agent.chat(DEVICE, "Удали заметку n-1")
        self.assertEqual(asked["status"], "confirm")
        refused = agent.confirm(DEVICE, asked["conversation_id"], asked["pending"]["id"], False)
        self.assertEqual((refused["status"], refused["reply"]), ("answer", "Хорошо, не удаляю."))
        self.assertEqual(agent.notes.count(DEVICE), 1)
        self.assertEqual(refused["tool_log"][0]["outcome"], "rejected")
        # Результат невыполненной заявки — JSON: GigaChat отклоняет простой текст в результате функции.
        self.assertEqual(json.loads(model.seen[-1][-1]["content"]), {"status": "cancelled", "message": "Пользователь отменил операцию."})

    def test_invalid_mutating_call_never_reaches_the_user(self) -> None:
        model = Scripted(call("create_note", title="Без текста"), call("create_note", title="Порты", text="8799"), say("Сохранил."))
        result = make_agent(model).chat(DEVICE, "Сохрани")
        self.assertEqual(result["status"], "confirm")
        self.assertEqual(result["steps"], 2)
        self.assertEqual(result["tool_log"][0]["outcome"], "error")
        self.assertTrue(result["tool_log"][0]["summary"].startswith("Инструменту create_note нужен арг"), result["tool_log"][0]["summary"])
        self.assertEqual(model.seen[1][-1]["content"], '{"error": "Инструменту create_note нужен аргумент text"}')

    def test_ask_user_ends_the_turn_and_the_dialogue_continues(self) -> None:
        model = Scripted(call("ask_user", question="Какую именно заметку удалить?"), say("Удалил."))
        agent = make_agent(model)
        asked = agent.chat(DEVICE, "Удали заметку")
        self.assertEqual((asked["status"], asked["reply"]), ("clarify", "Какую именно заметку удалить?"))
        self.assertIsNone(asked.get("pending"))
        followed = agent.chat(DEVICE, "Первую", asked["conversation_id"])
        self.assertEqual((followed["status"], followed["conversation_id"]), ("answer", asked["conversation_id"]))
        # Вопрос помощника остался в истории: пользователь ответил на него, а не начал заново.
        self.assertEqual([item["content"] for item in model.seen[1] if item["role"] == "assistant"], ["Какую именно заметку удалить?"])

    def test_tool_error_is_relayed_to_the_model(self) -> None:
        model = Scripted(call("delete_note", id="n-nope"), say("Заметки с таким id нет — удалять нечего."))
        agent = make_agent(model)
        asked = agent.chat(DEVICE, "Удали заметку n-nope")
        done = agent.confirm(DEVICE, asked["conversation_id"], asked["pending"]["id"], True)
        self.assertEqual((done["status"], done["reply"]), ("answer", "Заметки с таким id нет — удалять нечего."))
        self.assertEqual((done["tool_log"][0]["outcome"], done["tool_log"][0]["summary"]), ("error", "Заметка n-nope не найдена"))
        self.assertIn("не найдена", model.seen[-1][-1]["content"])

    def test_unknown_tool_and_string_arguments(self) -> None:
        weird = {"role": "assistant", "content": "", "function_call": {"name": "nope", "arguments": "не json"}}
        result = make_agent(Scripted(weird, say("Такого инструмента нет."))).chat(DEVICE, "Сделай что-нибудь")
        self.assertEqual((result["tool_log"][0]["outcome"], result["tool_log"][0]["summary"]), ("error", "инструмент nope не существует"))
        self.assertEqual(result["status"], "answer")

    def test_tool_call_written_as_text_is_parsed(self) -> None:
        """GigaChat пишет уточнение текстом «ask_user(…)»: это вызов, а не ответ."""
        result = make_agent(Scripted(say("ask_user(«Какую именно заметку удалить?»)"))).chat(DEVICE, "Удали заметку")
        self.assertEqual((result["status"], result["reply"]), ("clarify", "Какую именно заметку удалить?"))
        model = Scripted(say('create_note({"title": "Порты", "text": "8799"})'), say("Сохранил."))
        agent = make_agent(model)
        result = agent.chat(DEVICE, "Сохрани заметку про порты")
        self.assertEqual(result["status"], "confirm")
        self.assertEqual(json.loads(result["pending"]["arguments"]), {"title": "Порты", "text": "8799"})
        agent.confirm(DEVICE, result["conversation_id"], result["pending"]["id"], True)
        # В истории синтезированный вызов выглядит как обычный вызов функции.
        self.assertEqual(model.seen[1][-2]["function_call"]["name"], "create_note")

    def test_call_written_as_json_text_is_parsed(self) -> None:
        """GigaChat пишет вызов и так: function_call{ "function_name": …, "arguments": {…}} — это тоже вызов."""
        model = Scripted(say('function_call{  "function_name": "create_note",  "arguments": {"title": "Порты", "text": "8799"}}'), say("Сохранил."))
        asked = make_agent(model).chat(DEVICE, "Сохрани заметку про порты")
        self.assertEqual(asked["status"], "confirm")
        self.assertEqual(json.loads(asked["pending"]["arguments"]), {"title": "Порты", "text": "8799"})
        agent = make_agent(Scripted(say('{"name": "delete_note", "arguments": {"id": "n-1"}}')))
        asked = agent.chat(DEVICE, "Удали заметку n-1")
        self.assertEqual((asked["status"], asked["pending"]["tool"]), ("confirm", "delete_note"))

    def test_unparseable_text_call_gets_one_nudge_then_an_honest_failure(self) -> None:
        model = Scripted(say("create_note(заголовок Порты, текст 8799)"), call("create_note", title="Порты", text="8799"), say("Сохранил."))
        agent = make_agent(model)
        result = agent.chat(DEVICE, "Сохрани заметку про порты")
        self.assertEqual((result["status"], result["steps"]), ("confirm", 2))
        # Замечание — в системном промпте повторного вызова: GigaChat принимает system только первым.
        self.assertIn(TEXT_CALL_NUDGE, model.seen[1][0]["content"])
        agent.confirm(DEVICE, result["conversation_id"], result["pending"]["id"], True)
        # Замечание модели в истории диалога не остаётся.
        self.assertNotIn(TEXT_CALL_NUDGE, str(model.seen[2]))
        result = make_agent(Scripted(say("create_note Порты 8799"), call("create_note", title="Порты", text="8799"))).chat(DEVICE, "Сохрани")
        self.assertEqual(result["status"], "confirm")
        result = make_agent(Scripted(say("update_note(поменяй заголовок)"))).chat(DEVICE, "Поменяй заголовок")
        self.assertIn("Не получилось оформить вызов", result["reply"])
        self.assertEqual(result["steps"], 2)

    def test_repeated_failing_call_stops_the_turn_honestly(self) -> None:
        model = Scripted(*([call("get_note", id="n-nope")] * 3 + [say("Этого модель сказать не должна.")]))
        result = make_agent(model).chat(DEVICE, "Покажи заметку n-nope")
        self.assertEqual((result["status"], result["steps"]), ("answer", 3))
        self.assertIn("Не получилось: get_note трижды вернул ошибку «Заметка n-nope не найдена", result["reply"])
        self.assertEqual([item["outcome"] for item in result["tool_log"]], ["error"] * 3)
        self.assertEqual(len(model.seen), 3)

    def test_repeated_successful_call_returns_cached_result_with_a_hint(self) -> None:
        model = Scripted(call("list_tasks"), call("list_tasks"), say("Заданий два."))
        result = make_agent(model).chat(DEVICE, "Список заданий")
        self.assertEqual(result["status"], "answer")
        self.assertEqual([item["summary"] for item in result["tool_log"]], ["заданий в весь курс: 2", "повтор: заданий в весь курс: 2"])
        repeated = json.loads(model.seen[2][-1]["content"])
        self.assertIn("Не повторяй его", repeated["note"])
        self.assertEqual(repeated["tasks"], json.loads(model.seen[1][-1]["content"])["tasks"])

    def test_history_keeps_dialogue_but_only_the_current_turn_transcript(self) -> None:
        model = Scripted(call("search_course", query="порт трекера"), say("Трекер слушает 8799."), say("Да, 8799."))
        agent = make_agent(model)
        first = agent.chat(DEVICE, "Порт трекера?")
        self.assertEqual(first["status"], "answer")
        agent.chat(DEVICE, "Точно?", first["conversation_id"])
        # Внутри хода transcript виден целиком: результат функции идёт сразу за вызовом.
        self.assertEqual([item["role"] for item in model.seen[1][1:]], ["user", "assistant", "function"])
        # В следующем ходе от прошлого остались только реплики диалога — свои старые вызовы модель не видит и не повторяет.
        self.assertEqual([(item["role"], "function_call" in item) for item in model.seen[2][1:]],
                         [("user", False), ("assistant", False), ("user", False)])

    def test_write_request_gets_a_nudge_after_search(self) -> None:
        model = Scripted(call("search_course", query="w6t4"), call("create_note", title="w6t4", text="qwen2.5:7b"), say("Сохранил."))
        agent = make_agent(model)
        asked = agent.chat(DEVICE, "Найди в курсе конфигурацию из w6t4 и сохрани заметку")
        self.assertEqual(asked["status"], "confirm")
        self.assertIn("Данные найдены", model.seen[1][0]["content"])
        self.assertNotIn("Данные найдены", model.seen[0][0]["content"])
        agent.confirm(DEVICE, asked["conversation_id"], asked["pending"]["id"], True)
        # После заявки напоминание не нужно — и его нет в последующих вызовах.
        self.assertNotIn("Данные найдены", model.seen[2][0]["content"])
        other = Scripted(call("search_course", query="w6t4"), say("Конфигурация: qwen2.5:7b"))
        result = make_agent(other).chat(DEVICE, "Что выбрано в w6t4?")
        self.assertEqual(result["status"], "answer")
        # Без просьбы сохранить напоминание не появляется.
        self.assertNotIn("Данные найдены", str([item[0] for item in other.seen]))

    def test_note_described_as_text_is_converted_into_a_call(self) -> None:
        draft = "#create note\n\nЗаголовок: Конфигурация w6t4\n\nТекст: qwen2.5:7b, Q4_K_M"
        model = Scripted(call("search_course", query="w6t4"), say(draft),
                         call("create_note", title="Конфигурация w6t4", text="qwen2.5:7b, Q4_K_M"), say("Сохранил."))
        asked = make_agent(model).chat(DEVICE, "Найди конфигурацию из w6t4 и сохрани заметку")
        self.assertEqual((asked["status"], asked["steps"]), ("confirm", 3))
        self.assertIn(TEXT_CALL_NUDGE, model.seen[2][0]["content"])
        # Черновик текстом не попадает в историю и не показывается пользователю.
        self.assertNotIn("#create note", str(model.seen[2]))
        self.assertNotIn("#create note", asked["reply"])

    def test_write_step_finishes_an_explicit_save_request_the_model_dropped(self) -> None:
        draft = "#create note\n\nЗаголовок: W\n\nТекст: T"
        model = Scripted(call("search_course", query="w6t4"), say(draft), say(draft),
                         call("create_note", title="Конфигурация w6t4", text="qwen2.5:7b"), say("Сохранил."))
        asked = make_agent(model).chat(DEVICE, "Найди конфигурацию из w6t4 и сохрани заметку")
        # Модель дважды описала заметку текстом: агент сам требует create_note на чистом transcript.
        self.assertEqual((asked["status"], asked["steps"]), ("confirm", 4))
        self.assertEqual(model.tools[-1], "create_note")
        self.assertEqual(asked["tool_log"][-1]["summary"], "шаг записи: ожидает подтверждения")
        materials = model.seen[-1][1]["content"]
        self.assertIn("Найденные фрагменты курса", materials)
        self.assertIn("w4t5/README.md | w4t5 — оркестрация MCP", materials)
        self.assertEqual(json.loads(asked["pending"]["arguments"]), {"title": "Конфигурация w6t4", "text": "qwen2.5:7b"})

    def test_write_step_without_course_materials(self) -> None:
        # Модель объявила «создал заметку» текстом, не вызвав инструмент: заявка всё равно будет.
        model = Scripted(say("Создал заметку «Порты» с текстом 8799."), say("Создал заметку «Порты» с текстом 8799."),
                         call("create_note", title="Порты", text="8799"), say("Готово."))
        asked = make_agent(model).chat(DEVICE, "Сохрани заметку «Порты» с текстом: 8799")
        self.assertEqual((asked["status"], asked["steps"]), ("confirm", 3))
        self.assertIn("Фрагменты курса не находили", model.seen[2][1]["content"])
        self.assertEqual(json.loads(asked["pending"]["arguments"]), {"title": "Порты", "text": "8799"})

    def test_write_step_fails_honestly_when_arguments_are_invalid(self) -> None:
        draft = "#create note"
        model = Scripted(call("search_course", query="w6t4"), say(draft), say(draft), call("create_note", title="Без текста"))
        result = make_agent(model).chat(DEVICE, "Найди конфигурацию из w6t4 и сохрани заметку")
        self.assertEqual(result["status"], "answer")
        self.assertIn("Не получилось оформить вызов", result["reply"])
        self.assertEqual(result["tool_log"][-1]["outcome"], "error")

    def test_confirm_answer_in_text_does_not_create_a_second_pending(self) -> None:
        model = Scripted(call("create_note", title="Порты", text="8799"), say("Создал заметку «Порты»."), say("Создал заметку «Порты»."))
        agent = make_agent(model)
        asked = agent.chat(DEVICE, "Сохрани заметку «Порты» с текстом: 8799")
        done = agent.confirm(DEVICE, asked["conversation_id"], asked["pending"]["id"], True)
        self.assertEqual((done["status"], "pending" in done), ("answer", False))
        self.assertEqual(agent.notes.count(DEVICE), 1)

    def test_write_step_after_the_step_limit(self) -> None:
        model = Scripted(call("search_course", query="w6t4"), call("list_tasks"), call("list_tasks"), call("list_tasks"),
                         call("create_note", title="W", text="T"), say("Сохранил."))
        result = make_agent(model, max_steps=4).chat(DEVICE, "Найди конфигурацию из w6t4 и сохрани заметку")
        self.assertEqual((result["status"], result["steps"]), ("confirm", 5))

    def test_step_limit_is_reported_honestly(self) -> None:
        result = make_agent(Scripted(call("list_tasks")), max_steps=3).chat(DEVICE, "Список заданий")
        self.assertIn("Не удалось закончить за 3 шагов", result["reply"])
        self.assertEqual(result["steps"], 3)
        self.assertEqual(len(result["tool_log"]), 3)

    def test_new_message_closes_the_pending_action(self) -> None:
        model = Scripted(call("create_note", title="Порты", text="8799"), say("Сохранил."), say("Хорошо, не сохраняю."))
        agent = make_agent(model)
        asked = agent.chat(DEVICE, "Сохрани")
        later = agent.chat(DEVICE, "Передумал", asked["conversation_id"])
        self.assertEqual((later["status"], agent.notes.count(DEVICE)), ("answer", 0))
        # Последним в истории стоит новое сообщение пользователя, перед ним — итог закрытой заявки.
        self.assertIn("не подтвердил", model.seen[1][-2]["content"])

    def test_conversations_are_isolated_and_model_errors_propagate(self) -> None:
        agent = make_agent(Scripted(say("Привет.")))
        first = agent.chat(DEVICE, "Привет")
        with self.assertRaises(AgentError):
            agent.chat("device-b", "Привет", first["conversation_id"])
        with self.assertRaises(AgentError):
            agent.chat(DEVICE, "Привет", "нет-такого-диалога")
        dead = make_agent(Scripted(LlmError("облако молчит")))
        with self.assertRaises(LlmError):
            dead.chat(DEVICE, "Что в курсе про порты?")

    def test_small_talk_is_answered_by_a_rule_without_the_model(self) -> None:
        model = Scripted(say("Не должно прозвучать."))
        agent = make_agent(model)
        for text in ("Спасибо!", "привет", "Ок"):
            result = agent.chat(DEVICE, text)
            self.assertEqual((result["status"], result["answered_by"], result["model"]), ("answer", "rule", ""))
            self.assertIn("Пожалуйста" if text.startswith("Спас") else ("Привет" if text == "привет" else "Хорошо"),
                          result["reply"])
        self.assertEqual(len(model.seen), 0)
        self.assertFalse(make_agent(Scripted(say("Живой ответ")), small_talk=False).chat(DEVICE, "Спасибо")["reply"].startswith("Пожалуйста"))

    def test_small_talk_in_the_middle_of_a_dialog_is_answered_by_a_rule(self) -> None:
        model = Scripted(say("Тема задания w1t1 — авторизация."), say("Не должно прозвучать."))
        agent = make_agent(model)
        first = agent.chat(DEVICE, "Какая тема задания w1t1?")
        thanks = agent.chat(DEVICE, "Спасибо!", first["conversation_id"])
        self.assertEqual((thanks["answered_by"], thanks["model"], thanks["conversation_id"]), ("rule", "", first["conversation_id"]))
        self.assertIn("Пожалуйста", thanks["reply"])
        self.assertEqual(len(model.seen), 1)  # модель вызвана только один раз — на первый вопрос
        after = agent.chat(DEVICE, "А какая тема w1t2?", first["conversation_id"])
        self.assertEqual(after["answered_by"], "model")
        self.assertEqual(len(model.seen), 2)  # история диалога сохранена

    def test_small_talk_does_not_cancel_a_pending_confirmation(self) -> None:
        model = Scripted(call("create_note", title="Порты", text="8799"))
        agent = make_agent(model)
        asked = agent.chat(DEVICE, "Сохрани заметку с портом трекера")
        self.assertEqual(asked["status"], "confirm")
        other = Scripted(say("Хорошо, отменил."))
        agent.model = other
        reply = agent.chat(DEVICE, "Спасибо", asked["conversation_id"])
        self.assertEqual(reply["answered_by"], "model")
        self.assertEqual(len(other.seen), 1)  # заявка закрыта, модель узнала, что операция не состоялась


class StubModelTest(unittest.TestCase):
    def test_stub_walks_through_search_and_confirmed_creation(self) -> None:
        agent = make_agent(StubAgentModel())
        asked = agent.chat(DEVICE, "Сохрани в заметку, что говорит w4t5 про трекер")
        self.assertEqual((asked["status"], asked["pending"]["tool"]), ("confirm", "create_note"))
        done = agent.confirm(DEVICE, asked["conversation_id"], asked["pending"]["id"], True)
        self.assertEqual(done["status"], "answer")
        self.assertEqual(agent.notes.list(DEVICE, "заглушка")[0]["title"], "Сохрани в заметку, что говорит w4t5 про трекер")


if __name__ == "__main__":
    unittest.main()
