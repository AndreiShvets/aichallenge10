"""Агент внутри продукта: диалог с моделью, которая сама выбирает инструменты сервиса.

Цикл: сообщение пользователя → модель → вызов инструмента → результат модели → … до ответа.
Три правила модель соблюдать обязана, но им не доверяют — они продублированы кодом:
- изменяющий инструмент не выполняется сразу, а становится заявкой на подтверждение (status confirm);
- вопрос модели пользователю (ask_user) заканчивает реплику статусом clarify;
- ошибка инструмента возвращается модели как результат: она сообщает о ней, а не выдумывает;
- вызов инструмента, написанный моделью текстом («ask_user(…»)»), разбирается как вызов: GigaChat так делает в уточнениях.
"""

from __future__ import annotations

import dataclasses
import json
import re
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from gigachat_client import GigaChatClient, GigaChatError, default_ca_cert_files
from cache import AnswerCache, cache_key
from resilience import BusyError, gate, retry_transient
from assistant import Assistant
from config import Settings
from llm import Backend, LlmError
from metrics import METRICS
from notes import NoteStore
from observer import OBSERVER_TOOLS
from prometheus import Prometheus
from retrieval import Chunk
from tools import ASK_USER, TOOLS, Course, ToolContext, ToolRegistry

DEFAULT_MAX_STEPS = 6
CONVERSATION_TTL = 1800.0  # секунд; диалог старше выбрасывается вместе с его заявками
MAX_CONVERSATIONS = 500
HISTORY_MESSAGES = 24  # лимит реплик диалога вместе с transcript текущего хода: диалоги короткие, это страховка

SYSTEM_PROMPT = (
    "Ты — помощник внутри сервиса «Ассистент по курсу» для студента учебного курса по ИИ. "
    "Документацию курса ты знаешь только через инструменты и работаешь с заметками пользователя.\n"
    "Правила:\n"
    "- Отвечай по-русски, кратко и по делу.\n"
    "- Факты о курсе бери только через search_course, get_task, list_tasks и называй источник (файл и раздел). "
    "Если в найденных фрагментах ответа нет, прямо скажи об этом; о содержании курса пользователя не спрашивай. "
    "Упоминание термина без объяснения — не ответ: скажи, что курс лишь упоминает его, и не объясняй термин от себя.\n"
    "- Идентификатор заметки бери только из результатов list_notes или get_note; для новой заметки идентификатор не нужен.\n"
    "- «Сохрани», «запиши», «создай заметку» — вызови create_note с новым заголовком и текстом. Если текст заметки дан "
    "в запросе, больше ничего не нужно; если его надо найти в курсе — сначала search_course, затем create_note. "
    "Перед create_note list_notes и get_note не нужны. update_note — только когда пользователь просит изменить уже существующую заметку.\n"
    "- Подтверждение изменения показывает система, а не ты: вызывай create_note, update_note и delete_note сразу, "
    "не спрашивай разрешения текстом («Создать? Да/Нет» — ошибка).\n"
    "- Если не хватает данных о заметках пользователя (какая заметка, что сохранить, какой тег), вызови ask_user с одним коротким вопросом.\n"
    "- Инструменты вызывай только механизмом функций: имя инструмента в тексте ответа — ошибка.\n"
    "- Если инструмент вернул ошибку, скажи о ней пользователю прямо и не выдавай результат, которого нет.\n"
    "- Один и тот же вызов не повторяй: результат будет тот же. Получил данные — делай следующий шаг или отвечай.\n"
    "- Если пользователь просит несколько вещей, выполняй их по очереди.\n"
    "- О состоянии сервиса — запросы, ошибки, нагрузка, расход, бюджет — отвечай только через service_summary, "
    "error_rate, tool_usage, top_requests и budget_status: называй период и числа из результата. "
    "Если мониторинг недоступен, так и скажи, не оценивая на глаз."
)


class AgentError(ValueError):
    """Диалог или заявка не найдены — пользователю вернётся 404."""


class TurnDeadline(Exception):
    """Время на реплику истекло: не ошибка модели, а отдельный исход с честным частичным ответом."""


class AgentModel(Protocol):
    """Что агенту нужно от модели: имя и один ответ по истории и списку инструментов."""

    model: str

    def reply(self, messages: list[dict[str, Any]], functions: list[dict[str, Any]],
             tool: str | None = None) -> dict[str, Any]: ...


class GigaChatModel:
    """GigaChat с вызовом функций: та же схема запроса, что в w4t5."""

    def __init__(self, backend: Backend, model: str = "") -> None:
        self.backend = backend
        self.model = model or backend.model

    def reply(self, messages: list[dict[str, Any]], functions: list[dict[str, Any]],
             tool: str | None = None) -> dict[str, Any]:
        assert self.backend.gigachat is not None
        body = {"model": self.model, "messages": messages, "functions": functions,
                "function_call": {"name": tool} if tool else "auto", "temperature": 0, "max_tokens": 800}
        started = time.monotonic()
        try:
            token = self.backend.gigachat.get_access_token(True)
            with gate("gigachat"):
                # 429/5xx/обрывы повторяем до двух раз с паузой: облако под нагрузкой отвечает 429 дольше секунды
                data = retry_transient(lambda: self.backend.gigachat.chat_messages(token, body), attempts=3, pause=2.0)
        except BusyError:
            METRICS.record_model("gigachat", self.model, None, time.monotonic() - started, "busy")
            raise  # api.py ответит 503 «занято»; посреди цикла — честный частичный ответ
        except GigaChatError as exc:
            METRICS.record_model("gigachat", self.model, None, time.monotonic() - started, "error")
            raise LlmError(f"облако не ответило: {exc}") from exc
        message = ((data.get("choices") or [{}])[0].get("message") or {})
        if not isinstance(message, dict):
            raise LlmError(f"неожиданный ответ облака: {str(data)[:200]}")
        METRICS.record_model("gigachat", self.model, data.get("usage"), time.monotonic() - started, "ok")
        return message


class StubAgentModel:
    """Модель-заглушка: детерминированные сценарии по словам сообщения — для тестов, CI и демо без токенов.

    Умеет искать в курсе, предлагать заметку (с подтверждением), перечислять заметки и предлагать удаление.
    """

    model = "заглушка"

    def reply(self, messages: list[dict[str, Any]], functions: list[dict[str, Any]],
             tool: str | None = None) -> dict[str, Any]:
        user = next((str(item.get("content")) for item in reversed(messages) if item.get("role") == "user"), "")
        last = messages[-1]
        lowered = user.lower()
        wants_delete = "удали" in lowered
        wants_note = not wants_delete and any(word in lowered for word in ("сохрани", "запиши", "заметку", "заметка"))
        wants_list = wants_delete or "мои заметки" in lowered or ("сколько" in lowered and "замет" in lowered)
        if last.get("role") != "function":
            if wants_list:
                return _call("list_notes", {})
            return _call("search_course", {"query": user})
        name = last.get("name")
        content = _json(last.get("content"))
        if content.get("status") == "cancelled":
            return {"role": "assistant", "content": "Хорошо, ничего не меняю."}
        if "error" in content:
            return {"role": "assistant", "content": f"Не получилось: {content['error']}"}
        if name == "search_course":
            fragments = content.get("fragments") or []
            first = fragments[0]["text"] if fragments else ""
            if wants_note and first:
                return _call("create_note", {"title": user[:MAX_STUB_TITLE], "text": first, "tags": ["заглушка"]})
            reply = f"{first} (источник: {fragments[0]['source']})" if fragments else "Ничего не нашлось в документах курса."
            return {"role": "assistant", "content": reply}
        if name == "list_notes":
            notes = content.get("notes") or []
            if wants_delete:
                if not notes:
                    return {"role": "assistant", "content": "У вас нет заметок — удалять нечего."}
                return _call("delete_note", {"id": notes[0]["id"]})
            titles = ", ".join(f"«{note['title']}»" for note in notes[:5]) or "—"
            return {"role": "assistant", "content": f"У вас заметок: {content.get('total', 0)}. Последние: {titles}"}
        if name == "create_note":
            return {"role": "assistant", "content": f"Сохранил заметку «{content.get('title', '')}»."}
        if name == "delete_note":
            return {"role": "assistant", "content": f"Удалил заметку «{content.get('title', '')}»."}
        return {"role": "assistant", "content": "Готово."}


MAX_STUB_TITLE = 60


def _call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {"role": "assistant", "content": "", "function_call": {"name": name, "arguments": arguments}}


def _json(text: Any) -> dict[str, Any]:
    try:
        value = json.loads(text) if isinstance(text, str) else text
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


@dataclass
class PendingAction:
    """Заявка модели на изменение: выполняется только после подтверждения пользователя."""

    id: str
    tool: str
    title: str
    arguments: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        # Аргументы — JSON-строкой по контракту: состав полей зависит от инструмента.
        return {"id": self.id, "tool": self.tool, "title": self.title,
                "arguments": json.dumps(self.arguments, ensure_ascii=False)}


@dataclass
class Conversation:
    id: str
    client_id: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    pending: PendingAction | None = None
    updated: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock)


class Agent:
    """Диалоги по устройствам: история в памяти с временем жизни, заметки — в хранилище."""

    def __init__(self, model: AgentModel, registry: ToolRegistry, notes: NoteStore, course: Course,
                 retrieve: Callable[[str], list[Chunk]], max_steps: int = DEFAULT_MAX_STEPS,
                 prometheus: Prometheus | None = None, cache: AnswerCache | None = None,
                 tools_by_intent: bool = True, small_talk: bool = True, turn_deadline: float = 50.0) -> None:
        self.model = model
        self.registry = registry
        self.notes = notes
        self.course = course
        self.retrieve = retrieve
        self.max_steps = max_steps
        self.prometheus = prometheus
        self.cache = cache
        self.tools_by_intent = tools_by_intent
        self.small_talk = small_talk
        self.turn_deadline = turn_deadline
        self._conversations: dict[str, Conversation] = {}
        self._lock = threading.Lock()

    def chat(self, client_id: str, text: str, conversation_id: str | None = None) -> dict[str, Any]:
        """Реплика пользователя; новый диалог, если conversation_id не задан."""
        if conversation_id is None:
            # Первая реплика: мелочи отвечаются правилом, повторные вопросы курса — из кэша, без модели.
            greeting = small_talk_reply(text) if self.small_talk else None
            if greeting is not None:
                conversation = self._conversation(client_id, None)
                with conversation.lock:
                    conversation.messages.append({"role": "user", "content": text})
                    conversation.messages.append({"role": "assistant", "content": greeting})
                    return self._response(conversation, "answer", greeting, [], [], time.monotonic(), 0, answered_by="rule")
            cached = self._cached_turn(client_id, text) if self.cache is not None and not WRITE_INTENT.search(text) else None
            if cached is not None:
                return cached
        conversation = self._conversation(client_id, conversation_id)
        with conversation.lock:
            if conversation.pending is not None:
                # Пользователь не ответил на заявку и написал другое: модель должна узнать, что операция не состоялась.
                self._close_pending(conversation, "Пользователь не подтвердил операцию и написал другое сообщение.")
            conversation.messages.append({"role": "user", "content": text})
            return self._run(conversation)

    def _cached_turn(self, client_id: str, text: str) -> dict[str, Any] | None:
        """Ответ на первую реплику из кэша: диалог создаётся, чтобы продолжение имело историю."""
        assert self.cache is not None
        hit = self.cache.get(cache_key("chat", text))
        METRICS.cache("chat", hit is not None)
        if hit is None:
            return None
        conversation = self._conversation(client_id, None)
        with conversation.lock:
            conversation.messages.append({"role": "user", "content": text})
            conversation.messages.append({"role": "assistant", "content": hit["reply"]})
            return self._response(conversation, "answer", hit["reply"], hit["sources"], hit["tool_log"],
                                  time.monotonic(), 0, answered_by="cache")

    def confirm(self, client_id: str, conversation_id: str, pending_id: str, accept: bool) -> dict[str, Any]:
        """Ответ на заявку: «да» выполняет инструмент и продолжает диалог, «нет» сообщает модели об отказе."""
        with self._lock:
            conversation = self._find(client_id, conversation_id)
        with conversation.lock:
            pending = conversation.pending
            if pending is None or pending.id != pending_id:
                raise AgentError("Заявка не найдена или уже обработана")
            conversation.pending = None
            log: list[dict[str, Any]] = []
            if accept:
                result = self.registry.execute(pending.tool, pending.arguments, self._context(client_id))
                content = json.dumps(result.data, ensure_ascii=False)
                log.append({"tool": pending.tool, "arguments": pending.to_dict()["arguments"],
                            "outcome": "ok" if result.ok else "error", "summary": result.summary})
                METRICS.tool(pending.tool, "ok" if result.ok else "error")
            else:
                content = _cancelled("Пользователь отменил операцию.")
                log.append({"tool": pending.tool, "arguments": pending.to_dict()["arguments"], "outcome": "rejected",
                            "summary": "пользователь отказался"})
                METRICS.tool(pending.tool, "rejected")
            # В истории уже стоит вызов функции без результата — теперь результат есть. Просьба о записи обработана:
            # ответ модели текстом («создал заметку…») не должен порождать вторую заявку.
            conversation.messages.append({"role": "function", "name": pending.tool, "content": content})
            return self._run(conversation, log, handled=True)

    # --- внутреннее -----------------------------------------------------------------

    def _run(self, conversation: Conversation, log: list[dict[str, Any]] | None = None, handled: bool = False) -> dict[str, Any]:
        started = time.monotonic()
        log = log if log is not None else []
        sources: list[dict[str, str]] = []
        context = self._context(conversation.client_id)
        steps = 0
        failed: dict[str, tuple[int, str]] = {}  # сколько раз вызов с такими аргументами вернул ошибку и её текст
        done: dict[str, tuple[str, dict[str, Any]]] = {}  # успешные вызовы: повтор возвращает тот же результат с подсказкой
        request = next((str(item.get("content")) for item in reversed(conversation.messages) if item.get("role") == "user"), "")
        write_intent, wrote = WRITE_INTENT.search(request) is not None, handled

        def unfinished_write() -> dict[str, Any] | None:
            """Явная просьба сохранить осталась без заявки — детерминированный шаг записи или None."""
            if not (write_intent and not wrote) or time.monotonic() - started > self.turn_deadline:
                return None
            return self._write_step(conversation, request, sources, log, started, steps)

        def classified(parsed: tuple[dict[str, Any] | None, str | None]) -> tuple[dict[str, Any] | None, str | None]:
            """Просьба сохранить, а модель ответила текстом (часто «#create note … Заголовок: …» или «создал заметку»): это вызов, описанный словами, а не ответ."""
            call, reply = parsed
            return call, None if call is None and reply is not None and write_intent and not wrote else reply

        schemas = self.registry.schemas(tools_for(request) if self.tools_by_intent else None)
        first_turn = sum(1 for item in conversation.messages if item.get("role") == "user") == 1

        def ask(messages: list[dict[str, Any]]) -> dict[str, Any]:
            if time.monotonic() - started > self.turn_deadline:
                raise TurnDeadline("превышено время на реплику")
            return self.model.reply(messages, schemas)

        def partial(head: str) -> dict[str, Any]:
            # Модель отказала посреди цикла: пользователь получает то, что уже собрано, а не пустоту.
            done_items = "; ".join(f"{item['tool']} → {item['outcome']}" for item in log) or "ничего не успел"
            reply = f"{head}. Успел сделать: {done_items}. Попробуйте повторить через минуту."
            conversation.messages.append({"role": "assistant", "content": reply})
            return self._response(conversation, "answer", reply, sources, log, started, steps)

        while steps < self.max_steps:
            steps += 1
            system = SYSTEM_PROMPT
            if write_intent and not wrote and sources:
                # Модель нашла данные, но тянется к чтению заметок вместо записи: напоминание держит её на задаче.
                system += "\n" + WRITE_NUDGE
            messages = [{"role": "system", "content": system}, *self._history(conversation)]
            try:
                call, reply = classified(self._parse(ask(messages)))
                if call is None and reply is None and steps < self.max_steps:
                    # Модель написала вызов текстом, но аргументы не разобрать: повторяем с замечанием в системном промпте.
                    # В истории замечание не остаётся.
                    steps += 1
                    METRICS.retry("text_call_nudge")
                    nudged = [{"role": "system", "content": system + "\n" + TEXT_CALL_NUDGE}, *messages[1:]]
                    call, reply = classified(self._parse(ask(nudged)))
            except TurnDeadline:
                METRICS.retry("turn_deadline")
                return partial("Не успел закончить: превышено время на реплику")
            except (LlmError, BusyError) as exc:
                if not log:
                    raise  # первый же шаг не состоялся — честный 503 из api.py
                METRICS.retry("model_failed_midway")
                head = "Очередь к облаку переполнена" if isinstance(exc, BusyError) else "Модель перестала отвечать"
                return partial(f"{head} ({str(exc)[:80]})")
            if call is None:
                forced = unfinished_write()
                if forced is not None:
                    return forced
                reply = reply or "Не получилось оформить вызов инструмента. Попробуйте переформулировать запрос."
                conversation.messages.append({"role": "assistant", "content": reply})
                return self._remember(request, write_intent, first_turn, log,
                                      self._response(conversation, "answer", reply, sources, log, started, steps))
            name = str(call.get("name") or "")
            arguments = _arguments(call.get("arguments"))
            if name == ASK_USER["name"]:
                question = str(arguments.get("question") or "").strip() or "Уточните, пожалуйста, что именно нужно?"
                conversation.messages.append({"role": "assistant", "content": question})
                return self._response(conversation, "clarify", question, sources, log, started, steps)
            tool = self.registry.get(name)
            if tool is not None and tool.mutating:
                problem = self.registry.check(name, arguments)
                if problem:
                    # Невыполнимую заявку пользователь подтверждать не должен: ошибка сразу уходит модели.
                    self._record(conversation, call, name, {"error": problem})
                    log.append({"tool": name, "arguments": _shown(arguments), "outcome": "error", "summary": problem})
                    METRICS.tool(name, "invalid")
                    METRICS.retry("invalid_call")
                    continue
                pending = PendingAction("p-" + uuid.uuid4().hex[:10], name, tool.confirmation(arguments) or name, arguments)
                conversation.pending = pending
                wrote = True
                conversation.messages.append({"role": "assistant", "content": "", "function_call": call})
                log.append({"tool": name, "arguments": _shown(arguments), "outcome": "pending", "summary": "ожидает подтверждения"})
                METRICS.tool(name, "pending")
                reply = f"Для «{pending.title}» нужно ваше подтверждение."
                return self._response(conversation, "confirm", reply, sources, log, started, steps, pending)
            key = f"{name}:{_shown(arguments)}"
            count, message = failed.get(key, (0, ""))
            if count >= 2:
                # Третий раз тот же вызов с той же ошибкой — это цикл, а не прогресс: честно останавливаемся.
                log.append({"tool": name, "arguments": _shown(arguments), "outcome": "error",
                            "summary": "повтор вызова, который уже вернул ошибку"})
                METRICS.retry("repeat")
                forced = unfinished_write()
                if forced is not None:
                    return forced
                reply = f"Не получилось: {name} трижды вернул ошибку «{message}», а исправить вызов не вышло. Уточните запрос."
                conversation.messages.append({"role": "assistant", "content": reply})
                return self._response(conversation, "answer", reply, sources, log, started, steps)
            result = self.registry.execute(name, arguments, context)
            data, summary = result.data, result.summary
            if not result.ok:
                failed[key] = (count + 1, result.summary)
            else:
                if key in done:
                    # Модель повторяет успешный вызов: результат тот же, но модели прямо говорят двигаться дальше.
                    data = {**done[key][1], "note": "Этот вызов уже выполнялся с тем же результатом. Не повторяй его: "
                                                    "сделай следующий шаг или ответь пользователю."}
                    summary = f"повтор: {summary}"
                done[key] = (result.summary, result.data)
            self._record(conversation, call, name, data)
            METRICS.tool(name, "ok" if result.ok else "error")
            log.append({"tool": name, "arguments": _shown(arguments), "outcome": "ok" if result.ok else "error",
                        "summary": summary})
            sources.extend(result.sources)
        forced = unfinished_write()
        if forced is not None:
            return forced
        reply = f"Не удалось закончить за {self.max_steps} шагов. Попробуйте разбить запрос на части."
        conversation.messages.append({"role": "assistant", "content": reply})
        return self._response(conversation, "answer", reply, sources, log, started, steps)

    def _remember(self, request: str, write_intent: bool, first_turn: bool,
                  log: list[dict[str, Any]], response: dict[str, Any]) -> dict[str, Any]:
        """Ответ на первую реплику, прошедший только через чтение, — в кэш: от устройства он не зависит."""
        if (self.cache is None or not first_turn or write_intent or response["status"] != "answer"
                or any(item["tool"] not in CACHEABLE_TOOLS for item in log)):
            return response
        self.cache.put(cache_key("chat", request), {"reply": response["reply"], "sources": response["sources"],
                                                   "tool_log": response["tool_log"]})
        return response

    def _write_step(self, conversation: Conversation, request: str, sources: list[dict[str, str]],
                    log: list[dict[str, Any]], started: float, steps: int) -> dict[str, Any] | None:
        """Один вызов, требующий create_note на чистом transcript: просьба пользователя и найденные фрагменты.

        Модели GigaChat после поиска редко переходят к записи сами — пишут заметку текстом или читают заметки.
        Содержание заметки по-прежнему пишет модель, выполнение — только через подтверждение пользователя.
        """
        tool = self.registry.get("create_note")
        assert tool is not None
        materials = "\n\n".join(f"[{number}] {item['source']} | {item['section']}\n{item['quote']}"
                                 for number, item in enumerate(sources, 1)) or "Фрагменты курса не находили: текст заметки возьми из просьбы пользователя."
        messages = [{"role": "system", "content": SYSTEM_PROMPT + "\n" + WRITE_STEP_NUDGE},
                    {"role": "user", "content": f"{request}\n\nНайденные фрагменты курса (источник | раздел | текст):\n{materials}"}]
        try:
            call, _ = self._parse(self.model.reply(messages, [tool.schema()], tool=tool.name))
        except (LlmError, BusyError):
            return None  # у пользователя остаётся честный ответ основного цикла, а не обрыв
        arguments = _arguments((call or {}).get("arguments"))
        if call is None or call.get("name") != tool.name:
            return None
        problem = self.registry.check(tool.name, arguments)
        if problem:
            log.append({"tool": tool.name, "arguments": _shown(arguments), "outcome": "error", "summary": problem})
            return None
        pending = PendingAction("p-" + uuid.uuid4().hex[:10], tool.name, tool.confirmation(arguments) or tool.name, arguments)
        conversation.pending = pending
        conversation.messages.append({"role": "assistant", "content": "", "function_call": call})
        log.append({"tool": tool.name, "arguments": _shown(arguments), "outcome": "pending",
                    "summary": "шаг записи: ожидает подтверждения"})
        METRICS.retry("write_step")
        METRICS.tool(tool.name, "pending")
        reply = f"Для «{pending.title}» нужно ваше подтверждение."
        return self._response(conversation, "confirm", reply, sources, log, started, steps + 1, pending)

    def _parse(self, message: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
        """Ответ модели — вызов инструмента или текст; (None, None) — вызов написан текстом без разбираемых аргументов."""
        call = message.get("function_call")
        if call:
            return call, None
        text = str(message.get("content") or "").strip()
        word = _TOOL_WORD.match(text)
        name = word.group(1) if word and word.group(1) in self.registry.names() else None
        if name is None:
            found = _json_call(text, self.registry.names())
            return (found, None) if found is not None else (None, text)
        written = _TEXT_CALL.fullmatch(text)
        inner = written.group(2).strip() if written else ""
        if name == ASK_USER["name"] and inner:
            return {"name": name, "arguments": {"question": inner.strip(_WRAPPING)}}, None
        arguments: dict[str, Any] | None = _arguments(inner) if inner else {}
        if not arguments:
            arguments = _object_inside(text)
        return ({"name": name, "arguments": arguments}, None) if arguments is not None else (None, None)

    def _response(self, conversation: Conversation, status: str, reply: str, sources: list[dict[str, str]],
                  log: list[dict[str, Any]], started: float, steps: int,
                  pending: PendingAction | None = None, answered_by: str = "model") -> dict[str, Any]:
        """answered_by: model — выбирала модель, rule — ответ кодом без модели, cache — повтор из кэша."""
        conversation.updated = time.monotonic()
        response: dict[str, Any] = {
            "conversation_id": conversation.id, "status": status, "reply": reply,
            "sources": _unique(sources), "tool_log": log,
            "answered_by": answered_by, "model": self.model.model if answered_by == "model" else "",
            "took_ms": int((time.monotonic() - started) * 1000), "steps": steps,
        }
        if pending is not None:
            response["pending"] = pending.to_dict()
        return response

    def _context(self, client_id: str) -> ToolContext:
        return ToolContext(client_id, self.notes, self.course, self.retrieve, self.prometheus)

    def _close_pending(self, conversation: Conversation, message: str) -> None:
        """Заявка закрыта без выполнения; модель узнаёт об этом репликой диалога, а не результатом функции."""
        assert conversation.pending is not None
        conversation.messages.append({"role": "assistant", "content": message})
        conversation.pending = None

    def _history(self, conversation: Conversation) -> list[dict[str, Any]]:
        """История для модели: реплики диалога за все ходы и рабочий transcript инструментов только текущего хода.

        Видя в истории собственные прошлые вызовы, GigaChat повторяет их вместо следующего шага (петля list_notes
        перед create_note), а старые результаты отвлекают и дорожают. Transcript текущего хода — с последнего
        сообщения пользователя — остаётся целиком: результат функции не может оторваться от вызова (иначе 422).
        """
        messages = conversation.messages
        last_user = max((index for index, item in enumerate(messages) if item.get("role") == "user"), default=0)
        dialogue = [item for item in messages[:last_user]
                    if item.get("role") == "user" or (item.get("role") == "assistant" and not item.get("function_call"))]
        start = max(0, len(dialogue) - (HISTORY_MESSAGES - (len(messages) - last_user)))
        return [dict(item) for item in dialogue[start:] + messages[last_user:]]

    @staticmethod
    def _record(conversation: Conversation, call: dict[str, Any], name: str, data: dict[str, Any]) -> None:
        """Вызов функции и её результат — двумя сообщениями истории, как ждёт GigaChat."""
        conversation.messages.append({"role": "assistant", "content": "", "function_call": call})
        conversation.messages.append({"role": "function", "name": name, "content": json.dumps(data, ensure_ascii=False)})

    def _conversation(self, client_id: str, conversation_id: str | None) -> Conversation:
        with self._lock:
            self._expire()
            if conversation_id is not None:
                return self._find(client_id, conversation_id)
            if len(self._conversations) >= MAX_CONVERSATIONS:
                oldest = min(self._conversations.values(), key=lambda item: item.updated)
                del self._conversations[oldest.id]
            conversation = Conversation(uuid.uuid4().hex[:16], client_id, updated=time.monotonic())
            self._conversations[conversation.id] = conversation
            return conversation

    def _find(self, client_id: str, conversation_id: str) -> Conversation:
        conversation = self._conversations.get(conversation_id)
        if conversation is None or conversation.client_id != client_id:
            raise AgentError("Диалог не найден или устарел")
        return conversation

    def _expire(self) -> None:
        now = time.monotonic()
        for key in [key for key, item in self._conversations.items() if now - item.updated > CONVERSATION_TTL]:
            del self._conversations[key]


def _arguments(raw: Any) -> dict[str, Any]:
    """GigaChat отдаёт аргументы объектом или JSON-строкой; мусор становится пустым объектом."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            value = json.loads(raw)
        except ValueError:
            return {}
        return value if isinstance(value, dict) else {}
    return {}


_TEXT_CALL = re.compile(r"\s*([a-z_]+)\s*\((.*)\)\s*$", re.S)
_TOOL_WORD = re.compile(r"\s*([a-z_]+)\b")
_WRAPPING = " «»\"'"
TEXT_CALL_NUDGE = ("Инструмент описан текстом вместо вызова. Оформи его вызовом функции: имя инструмента — в function_call, "
                   "аргументы — JSON-объект со всеми нужными полями.")
WRITE_INTENT = re.compile(r"(сохрани|запиши|создай|добавь)\b.{0,40}\bзамет", re.I)
WRITE_NUDGE = ("Данные найдены. Пользователь просил сохранить заметку: следующим шагом вызови create_note "
               "с заголовком и текстом из найденного.")
WRITE_STEP_NUDGE = ("Пользователь просил сохранить заметку из найденных материалов. Оформи создание заметки вызовом "
                    "create_note: title — короткий заголовок, text — краткий вывод из материалов по существу просьбы.")
# Инструменты по намерению: схемы всех 15 инструментов стоят ~1 400 токенов на каждом шаге, а заметки нужны
# только когда речь о заметках, наблюдатель — только о сервисе. Правила в коде, не в промпте.
NOTES_INTENT = re.compile(r"заметк|сохрани|запиши|удали|создай|добавь|измени|перепиш|тег", re.I)
OBSERVER_INTENT = re.compile(r"сервис|ошибк|расход|токен|стоим|метрик|нагрузк|бюджет|баланс|мониторинг|prometheus|grafana|"
                             r"статистик|отч[её]т|сводк|дашборд|p95|сколько (запросов|стоил|стоит|потрачено)", re.I)
COURSE_TOOLS = ["search_course", "list_tasks", "get_task", "count_fragments"]
NOTES_TOOLS = ["list_notes", "get_note", "create_note", "update_note", "delete_note"]
# Ответы таких реплик не зависят от устройства — их можно отдать другому пользователю с тем же вопросом.
CACHEABLE_TOOLS = set(COURSE_TOOLS) | {tool.name for tool in OBSERVER_TOOLS}
# Мелкие реплики не стоят вызова модели: ответ правилом, ноль токенов.
SMALL_TALK = [
    (re.compile(r"^\s*(спасибо|благодарю|спс|thanks)[\s!.]*$", re.I),
     "Пожалуйста! Если нужен курс или заметки — я здесь."),
    (re.compile(r"^\s*(привет|здравствуй|добрый\s+(день|вечер|утро)|hi|hello)[\s!.]*$", re.I),
     "Привет! Спросите о курсе, попросите сохранить заметку или узнайте состояние сервиса."),
    (re.compile(r"^\s*(ок|окей|хорошо|понятно|ясно)[\s!.]*$", re.I), "Хорошо. Что дальше?"),
]


def tools_for(message: str) -> list[str]:
    """Имена инструментов, которые модель увидит для этой реплики."""
    names = list(COURSE_TOOLS)
    if NOTES_INTENT.search(message):
        names += NOTES_TOOLS
    if OBSERVER_INTENT.search(message):
        names += [tool.name for tool in OBSERVER_TOOLS]
    return names


def small_talk_reply(text: str) -> str | None:
    for pattern, reply in SMALL_TALK:
        if pattern.match(text):
            return reply
    return None


def _cancelled(message: str) -> str:
    """Результат невыполненной заявки для модели: GigaChat требует от результата функции валидный JSON."""
    return json.dumps({"status": "cancelled", "message": message}, ensure_ascii=False)


def _json_call(text: str, names: set[str]) -> dict[str, Any] | None:
    """Вызов, записанный моделью JSON-объектом («function_call{ "function_name": …, "arguments": {…}}») или None."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        value = json.loads(text[start:end + 1])
    except ValueError:
        return None
    if not isinstance(value, dict):
        return None
    name = value.get("name") or value.get("function_name")
    if name not in names:
        return None
    return {"name": name, "arguments": _arguments(value.get("arguments"))}


def _object_inside(text: str) -> dict[str, Any] | None:
    """JSON-объект внутри текста («create_note({...})») или None."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        value = json.loads(text[start:end + 1])
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _shown(arguments: dict[str, Any]) -> str:
    """Аргументы для журнала в ответе: JSON-строка по контракту."""
    return json.dumps(arguments, ensure_ascii=False)


def _unique(sources: list[dict[str, str]]) -> list[dict[str, str]]:
    seen: set[tuple[str, str, str]] = set()
    result = []
    for source in sources:
        key = (source["source"], source["section"], source["quote"])
        if key not in seen:
            seen.add(key)
            result.append(source)
    return result


class NoCloudModel:
    """Агенту нужна облачная модель для выбора инструментов; без ключа честно сообщаем об этом."""

    model = "нет"

    def reply(self, messages: list[dict[str, Any]], functions: list[dict[str, Any]],
             tool: str | None = None) -> dict[str, Any]:
        raise LlmError("агенту нужен ключ GIGACHAT_CREDENTIALS: без облачной модели он не выбирает инструменты")


def build_agent(settings: Settings, assistant: Assistant, cache: AnswerCache | None = None) -> Agent:
    """Агент сервиса: инструменты, заметки устройства, документы курса и поиск из ассистента."""
    if settings.stub:
        model: AgentModel = StubAgentModel()
    elif assistant.cloud is None:
        model = NoCloudModel()
    else:
        backend = assistant.cloud
        if backend.gigachat is not None and settings.agent_step_timeout:
            # Шаг агента не должен висеть 120 с как запрос /api/ask: свой клиент с коротким таймаутом,
            # кэш токена общий с ассистентом.
            client = GigaChatClient(credentials=settings.gigachat_credentials, scope=settings.gigachat_scope,
                                    timeout=float(settings.agent_step_timeout), ca_cert_files=default_ca_cert_files(),
                                    token_cache_file=backend.gigachat.token_cache_file)
            backend = dataclasses.replace(backend, gigachat=client)
        model = GigaChatModel(backend, settings.agent_model)
    return Agent(model, ToolRegistry(TOOLS + OBSERVER_TOOLS), NoteStore(settings.notes_file), Course(assistant.chunks),
                 lambda question: assistant.retrieve(question).hits, settings.agent_steps, Prometheus(settings.prometheus_url),
                 cache, settings.tools_by_intent, settings.small_talk, float(settings.turn_deadline))
