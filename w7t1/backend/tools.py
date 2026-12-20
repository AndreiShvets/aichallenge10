"""Операции сервиса как инструменты для модели: описание, схема аргументов, исполнитель.

Одно и то же описание идёт в трёх местах — в поле functions запроса к модели, в GET /api/tools
и в журнал вызовов, который видит пользователь, — поэтому модели и людям нельзя разойтись.
Аргументы проверяются кодом по тем же границам, что объявлены в схеме: модель может ошибиться,
а исполнители получают только проверенные значения.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from notes import MAX_TAGS, MAX_TAG, MAX_TEXT, MAX_TITLE, NoteError, NoteStore
from prometheus import Prometheus, PrometheusError
from retrieval import Chunk

FRAGMENTS_RETURNED = 4
FRAGMENT_CHARS = 600
MAX_QUERY = 300
MAX_NOTE_ID = 40


class ToolError(ValueError):
    """Аргументы не прошли проверку — модель может исправить их и вызвать снова.

    hint — необязательная подсказка модели, что делать вместо этого; в журнал пользователю она не идёт.
    """

    def __init__(self, message: str, hint: str = "") -> None:
        super().__init__(message)
        self.hint = hint


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    summary: str  # одна строка для журнала вызовов в интерфейсе
    data: dict[str, Any]  # что уходит модели как результат функции
    # Фрагменты документов, на которые опирается ответ: попадут в sources ответа.
    sources: list[dict[str, str]] = field(default_factory=list)


@dataclass(frozen=True)
class ToolContext:
    """Что исполнителям нужно от сервиса: устройство, его заметки, документы курса, поиск и мониторинг."""

    client_id: str
    notes: NoteStore
    course: Course
    retrieve: Callable[[str], list[Chunk]]
    prometheus: Prometheus | None = None  # None — мониторинг не настроен: инструменты наблюдателя честно скажут об этом


def _task_key(task: str) -> tuple[int, int]:
    match = re.fullmatch(r"w(\d+)t(\d+)", task)
    return (int(match.group(1)), int(match.group(2))) if match else (99, 99)


class Course:
    """Документы курса глазами модели: задания, их темы, число фрагментов."""

    TASK = re.compile(r"^w\d+t\d+$")

    def __init__(self, chunks: list[Chunk]) -> None:
        self._by_task: dict[str, list[Chunk]] = {}
        for chunk in chunks:
            folder = chunk.source.split("/", 1)[0]
            if self.TASK.match(folder):
                self._by_task.setdefault(folder, []).append(chunk)

    def tasks(self, week: int | None = None) -> list[dict[str, Any]]:
        return [self.task(task) for task in sorted(self._by_task, key=_task_key)
                if week is None or _task_key(task)[0] == week]

    def task(self, task: str) -> dict[str, Any] | None:
        chunks = self._by_task.get(task)
        if not chunks:
            return None
        title_chunk = next((chunk for chunk in chunks if chunk.section.lower().startswith(task)), chunks[0])
        return {"task": task, "title": title_chunk.section, "intro": title_chunk.text[:FRAGMENT_CHARS],
                "documents": sorted({chunk.source for chunk in chunks}), "fragments": len(chunks)}

    def count(self, task: str | None) -> int:
        if task is None:
            return sum(len(chunks) for chunks in self._by_task.values())
        return len(self._by_task.get(task, ()))


# --- проверка аргументов ---------------------------------------------------------


def _string(args: dict[str, Any], key: str, *, max_len: int, optional: bool = False) -> str | None:
    value = args.get(key)
    if value is None or (isinstance(value, str) and not value.strip()):
        if optional:
            return None
        raise ToolError(f"Нужен аргумент {key}: непустая строка")
    if not isinstance(value, str):
        raise ToolError(f"Аргумент {key} должен быть строкой, получено {type(value).__name__}")
    value = value.strip()
    if len(value) > max_len:
        raise ToolError(f"Аргумент {key} длиннее {max_len} символов")
    return value


def _int(args: dict[str, Any], key: str, *, optional: bool = False) -> int | None:
    value = args.get(key)
    if value is None:
        if optional:
            return None
        raise ToolError(f"Нужен аргумент {key}: целое число")
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolError(f"Аргумент {key} должен быть целым числом")
    return value


def _tags(args: dict[str, Any], key: str = "tags") -> list[str]:
    value = args.get(key)
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ToolError(f"Аргумент {key} должен быть списком строк")
    if len(value) > MAX_TAGS:
        raise ToolError(f"Больше {MAX_TAGS} тегов")
    for tag in value:
        if len(tag) > MAX_TAG:
            raise ToolError(f"Тег длиннее {MAX_TAG} символов")
    return [tag.strip().lower() for tag in value if tag.strip()]


# --- исполнители -------------------------------------------------------------------


def _search_course(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    query = _string(args, "query", max_len=MAX_QUERY) or ""
    hits = ctx.retrieve(query)[:FRAGMENTS_RETURNED]
    fragments = [{"n": number, "source": hit.source, "section": hit.section, "text": hit.text[:FRAGMENT_CHARS]}
                 for number, hit in enumerate(hits, 1)]
    sources = [{"source": hit.source, "section": hit.section, "quote": hit.text[:300], "verified": True}
               for hit in hits]
    return ToolResult(True, f"найдено фрагментов: {len(hits)}", {"query": query, "fragments": fragments}, sources)


def _list_tasks(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    week = _int(args, "week", optional=True)
    if week is not None and not 1 <= week <= 20:
        raise ToolError("Аргумент week — номер недели от 1 до 20")
    tasks = ctx.course.tasks(week)
    items = [{"task": task["task"], "title": task["title"], "fragments": task["fragments"]} for task in tasks]
    scope = f"неделя {week}" if week is not None else "весь курс"
    return ToolResult(True, f"заданий в {scope}: {len(items)}", {"week": week, "tasks": items})


def _get_task(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    name = (_string(args, "task", max_len=10) or "").lower()
    info = ctx.course.task(name)
    if info is None:
        raise ToolError(f"Задания {name} нет в документах курса")
    return ToolResult(True, f"{name}: {info['title']}", info)


def _count_fragments(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    task = _string(args, "task", max_len=10, optional=True)
    name = task.lower() if task else None
    if name is not None and ctx.course.task(name) is None:
        raise ToolError(f"Задания {name} нет в документах курса")
    count = ctx.course.count(name)
    return ToolResult(True, f"фрагментов: {count}", {"task": name or "весь курс", "fragments": count})


def _list_notes(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    tag = _string(args, "tag", max_len=MAX_TAG, optional=True)
    notes = ctx.notes.list(ctx.client_id, tag)
    items = [{"id": note["id"], "title": note["title"], "tags": note["tags"], "updated_at": note["updated_at"]}
             for note in notes]
    scope = f" с тегом {tag}" if tag else ""
    return ToolResult(True, f"заметок{scope}: {len(items)}", {"tag": tag, "total": len(items), "notes": items})


def _get_note(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    note_id = _string(args, "id", max_len=MAX_NOTE_ID) or ""
    note = ctx.notes.get(ctx.client_id, note_id)
    if note is None:
        raise ToolError(f"Заметка {note_id} не найдена", "идентификатор заметки берут из list_notes; новую заметку создают через create_note")
    return ToolResult(True, f"заметка «{note['title']}»", note)


def _create_note(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    note = ctx.notes.create(ctx.client_id, _string(args, "title", max_len=MAX_TITLE) or "",
                            _string(args, "text", max_len=MAX_TEXT) or "", _tags(args))
    return ToolResult(True, f"заметка «{note['title']}» создана", note)


def _update_note(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    note_id = _string(args, "id", max_len=MAX_NOTE_ID) or ""
    note = ctx.notes.update(ctx.client_id, note_id,
                            title=_string(args, "title", max_len=MAX_TITLE, optional=True),
                            text=_string(args, "text", max_len=MAX_TEXT, optional=True),
                            tags=_tags(args))
    return ToolResult(True, f"заметка «{note['title']}» обновлена", note)


def _delete_note(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    note_id = _string(args, "id", max_len=MAX_NOTE_ID) or ""
    note = ctx.notes.delete(ctx.client_id, note_id)
    return ToolResult(True, f"заметка «{note['title']}» удалена", {"id": note["id"], "title": note["title"]})


# --- реестр -------------------------------------------------------------------------


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    run: Callable[[dict[str, Any], ToolContext], ToolResult]
    mutating: bool = False
    # Заголовок заявки на подтверждение: пользователь видит, что именно его просят разрешить.
    confirmation: Callable[[dict[str, Any]], str] = lambda args: ""

    def schema(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


def _confirmation(verb: str, key: str = "title") -> Callable[[dict[str, Any]], str]:
    return lambda args: f"{verb} «{args.get(key, '')}»".strip()


def _update_confirmation(args: dict[str, Any]) -> str:
    title = args.get("title")
    return f"Изменить заметку «{title}» ({args.get('id', '')})" if title else f"Изменить заметку {args.get('id', '')}"


_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,), "integer": (int,), "number": (int, float), "boolean": (bool,), "array": (list,), "object": (dict,),
}


def validate_arguments(args: dict[str, Any], schema: dict[str, Any], tool: str) -> str | None:
    """Минимальная проверка по JSON-схеме: обязательные поля, неизвестные поля и базовые типы.

    bool в Python — подкласс int, поэтому для integer он отдельно не подходит. Пределы длины
    и существование записей проверяют исполнители при выполнении.
    """
    if not isinstance(args, dict):
        return f"Аргументы {tool} должны быть объектом"
    properties = schema.get("properties", {})
    for key in schema.get("required", []):
        if args.get(key) in (None, ""):
            return f"Инструменту {tool} нужен аргумент {key}"
    for key, value in args.items():
        spec = properties.get(key)
        if spec is None:
            return f"У инструмента {tool} нет аргумента {key}"
        kind = str(spec.get("type"))
        types = _TYPES.get(kind, ())
        if types and isinstance(value, bool) != (kind == "boolean") and bool not in types:
            return f"Аргумент {key} инструмента {tool} должен быть {kind}"
        if types and not isinstance(value, types):
            return f"Аргумент {key} инструмента {tool} должен быть {kind}"
        if kind == "array":
            item_kind = str(spec.get("items", {}).get("type", "string"))
            item_types = _TYPES.get(item_kind, (str,))
            if not all(isinstance(item, item_types) for item in value):
                return f"Аргумент {key} инструмента {tool} — список значений типа {item_kind}"
    return None


_NOTE_ID = {"type": "string", "description": "Идентификатор существующей заметки вида n-xxxxxxxx — только из list_notes; по заголовку не искать"}

TOOLS: list[Tool] = [
    Tool(
        "search_course", "Поиск по документации курса: возвращает до четырёх фрагментов с источником и разделом.",
        {"type": "object", "properties": {"query": {"type": "string", "description": "Ключевые слова поиска, 2–5 слов, без «что такое», «найди» и «в курсе»"}},
         "required": ["query"]},
        _search_course),
    Tool(
        "list_tasks", "Задания курса: идентификатор (w3t1), тема и число фрагментов; можно отфильтровать по неделе.",
        {"type": "object", "properties": {"week": {"type": "integer", "description": "Номер недели, например 3"}}},
        _list_tasks),
    Tool(
        "get_task", "Одно задание: тема, вводный фрагмент README, документы, число фрагментов.",
        {"type": "object", "properties": {"task": {"type": "string", "description": "Идентификатор задания, например w3t1"}},
         "required": ["task"]},
        _get_task),
    Tool(
        "count_fragments", "Сколько фрагментов индекса у задания или во всём курсе.",
        {"type": "object", "properties": {"task": {"type": "string", "description": "Идентификатор задания; без него — весь курс"}}},
        _count_fragments),
    Tool(
        "list_notes", "Заметки пользователя: id, заголовок, теги; можно отфильтровать по тегу.",
        {"type": "object", "properties": {"tag": {"type": "string", "description": "Тег, например w4t5"}}},
        _list_notes),
    Tool(
        "get_note", "Полный текст заметки по её идентификатору.",
        {"type": "object", "properties": {"id": _NOTE_ID}, "required": ["id"]},
        _get_note),
    Tool(
        "create_note", "Создать новую заметку пользователя — инструмент для просьб «сохрани», «запиши», «создай заметку». Дубликаты допустимы: перед созданием ничего проверять не нужно. Подтверждение пользователю покажет система.",
        {"type": "object", "properties": {"title": {"type": "string", "description": "Заголовок, до 120 символов"},
                                          "text": {"type": "string", "description": "Текст заметки, до 2000 символов"},
                                          "tags": {"type": "array", "items": {"type": "string"}, "description": "Теги, например w4t5"}},
         "required": ["title", "text"]},
        _create_note, mutating=True, confirmation=_confirmation("Создать заметку")),
    Tool(
        "update_note", "Изменить заголовок, текст или теги существующей заметки — только если пользователь просит изменить её. Подтверждение покажет система.",
        {"type": "object", "properties": {"id": _NOTE_ID,
                                          "title": {"type": "string", "description": "Новый заголовок"},
                                          "text": {"type": "string", "description": "Новый текст"},
                                          "tags": {"type": "array", "items": {"type": "string"}, "description": "Новые теги"}},
         "required": ["id"]},
        _update_note, mutating=True, confirmation=_update_confirmation),
    Tool(
        "delete_note", "Удалить заметку по идентификатору. Подтверждение покажет система: вызывай сразу.",
        {"type": "object", "properties": {"id": _NOTE_ID}, "required": ["id"]},
        _delete_note, mutating=True, confirmation=lambda args: f"Удалить заметку {args.get('id', '')}"),
]

# Не инструмент, а способ модели спросить пользователя: цикл агента перехватывает его раньше исполнителей.
ASK_USER = {
    "name": "ask_user",
    "description": "Задать пользователю уточняющий вопрос, когда данных не хватает: какая заметка, какой тег, что именно сохранить. "
                   "Диалог продолжится с ответа пользователя.",
    "parameters": {"type": "object", "properties": {"question": {"type": "string", "description": "Вопрос пользователю"}},
                   "required": ["question"]},
}


class ToolRegistry:
    """Инструменты по имени: схемы для модели, описание для API и безопасный вызов."""

    def __init__(self, tools: list[Tool]) -> None:
        self._tools = {tool.name: tool for tool in tools}

    def schemas(self, names: list[str] | None = None) -> list[dict[str, Any]]:
        """Схемы для поля functions запроса к модели; names — подмножество по намерению реплики (ask_user всегда)."""
        tools = [tool for tool in self._tools.values() if names is None or tool.name in names]
        return [tool.schema() for tool in tools] + [ASK_USER]

    def describe(self) -> list[dict[str, Any]]:
        """Для GET /api/tools: то же, что видит модель, с признаком изменения данных.

        Схема уходит JSON-строкой: генераторы клиентов обоих языков выражают свободный объект
        как нетипизированный Any без сериализатора, а клиенту схема нужна только для показа.
        """
        return [{"name": tool.name, "description": tool.description, "mutating": tool.mutating,
                 "parameters": json.dumps(tool.parameters, ensure_ascii=False)} for tool in self._tools.values()] + [
            {"name": ASK_USER["name"], "description": ASK_USER["description"], "mutating": False,
             "parameters": json.dumps(ASK_USER["parameters"], ensure_ascii=False)}]

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> set[str]:
        return set(self._tools) | {ASK_USER["name"]}

    def check(self, name: str, args: dict[str, Any]) -> str | None:
        """Проверка аргументов по схеме без выполнения: для заявки на подтверждение.

        Возвращает текст ошибки или None. Проверяется то, что схема и объявляет: обязательные
        поля, неизвестные поля и базовые типы; пределы длины проверяют исполнители при выполнении.
        """
        tool = self.get(name)
        if tool is None:
            return f"Инструмента {name} нет"
        return validate_arguments(args, tool.parameters, tool.name)

    def execute(self, name: str, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        """Любая ошибка становится результатом для модели: она обязана сообщить о ней, а не выдумать."""
        tool = self.get(name)
        if tool is None:
            return ToolResult(False, f"инструмент {name} не существует", {"error": f"Инструмента {name} нет"})
        problem = validate_arguments(args, tool.parameters, tool.name)
        if problem:
            return ToolResult(False, problem, {"error": problem})
        try:
            return tool.run(args, ctx)
        except ToolError as exc:
            return ToolResult(False, str(exc), {"error": str(exc), **({"hint": exc.hint} if exc.hint else {})})
        except NoteError as exc:
            return ToolResult(False, str(exc), {"error": str(exc)})
        except PrometheusError as exc:
            return ToolResult(False, str(exc), {"error": str(exc),
                                               "hint": "мониторинг недоступен: скажи об этом пользователю и не выдумывай цифры"})
        except OSError as exc:
            return ToolResult(False, f"хранилище заметок недоступно: {exc}", {"error": "Хранилище заметок недоступно"})
