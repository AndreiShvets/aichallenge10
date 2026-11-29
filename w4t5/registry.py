"""Реестр MCP-серверов: один список инструментов для модели и маршрут вызова.

Каждый сервер подключается своим клиентом (stdio или HTTP), но модель видит
один общий список. Имя инструмента в нём всегда с префиксом сервера:
`tracker__search`, `chain__search`, `filesystem__read_file`. Так одинаковые имена
на разных серверах не путаются, а маршрут по имени однозначен. Разделитель
`__`, а не точка: точка в имени функции модель, по наблюдениям, не принимает
как вызов и пишет вызов текстом.

Сервер, который не ответил на рукопожатие, в реестр не попадает: его
инструменты модели не показываются, а причина сохраняется для отчёта. Остальные
серверы при этом работают.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from mcp_http_client import McpError, McpHttpClient, McpTool
from mcp_stdio_client import McpStdioClient, default_server_command

NAME_SEPARATOR = "__"


class McpConnection(Protocol):
    """Общий интерфейс клиентов: stdio и HTTP отличаются только транспортом."""

    def start(self) -> object: ...
    def list_tools(self) -> list[McpTool]: ...
    def call_tool(self, name: str, arguments: dict[str, Any]) -> str: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class ServerSpec:
    """Как подключаться к серверу: имя-префикс, транспорт и набор видимых инструментов.

    visible: None — показать все инструменты сервера; иначе только перечисленные.
    """

    label: str
    url: str | None = None
    command: list[str] | None = None
    visible: tuple[str, ...] | None = None


@dataclass(frozen=True)
class Route:
    """Куда отправить вызов: сервер и его исходное имя инструмента."""

    server: str
    tool_name: str


@dataclass
class Registry:
    """Подключённые серверы, общий список инструментов и карта маршрутов."""

    connections: dict[str, McpConnection] = field(default_factory=dict)
    tools: list[dict[str, Any]] = field(default_factory=list)
    routes: dict[str, Route] = field(default_factory=dict)
    unavailable: dict[str, str] = field(default_factory=dict)
    tools_by_server: dict[str, list[str]] = field(default_factory=dict)

    def schemas(self) -> list[dict[str, Any]]:
        """Схемы всех доступных инструментов для поля functions запроса к модели."""
        return list(self.tools)

    def route(self, public_name: str) -> Route:
        """Маршрут по имени инструмента, которое вернула модель."""
        route = self.routes.get(public_name)
        if route is None:
            raise McpError(f"Инструмента {public_name} нет ни в одном доступном сервере")
        return route

    def call(self, public_name: str, arguments: dict[str, Any]) -> str:
        """Вызов инструмента в его сервере; ошибка сервера или инструмента — McpError."""
        route = self.route(public_name)
        if route.server in self.unavailable:
            raise McpError(f"Сервер {route.server} недоступен: {self.unavailable[route.server]}")
        return self.connections[route.server].call_tool(route.tool_name, arguments)

    def close(self) -> None:
        """Закрывает все соединения; сбой одного не мешает закрыть остальные."""
        for connection in self.connections.values():
            try:
                connection.close()
            except OSError:
                pass
        self.connections.clear()


def _public_name(label: str, tool_name: str) -> str:
    return f"{label}{NAME_SEPARATOR}{tool_name}"


def _connect(spec: ServerSpec) -> McpConnection:
    if spec.url is not None:
        return McpHttpClient(spec.url)
    if spec.command is not None:
        return McpStdioClient(spec.command)
    raise McpError(f"У сервера {spec.label} не задан ни адрес, ни команда")


def build_registry(specs: list[ServerSpec]) -> Registry:
    """Поднимает серверы по очереди. Сбой одного фиксируется, остальные работают.

    Пустой список инструментов тоже считается сбоем: сервер, который не
    объявил ни одного инструмента, агенту бесполезен и не должен ломать список.
    """
    registry = Registry()
    for spec in specs:
        connection = _connect(spec)
        try:
            connection.start()
            tools = connection.list_tools()
            if not tools:
                raise McpError("сервер не объявил ни одного инструмента")
        except McpError as exc:
            registry.unavailable[spec.label] = str(exc)
            try:
                connection.close()
            except OSError:
                pass
            continue
        registry.connections[spec.label] = connection
        registry.tools_by_server[spec.label] = []
        for tool in tools:
            if spec.visible is not None and tool.name not in spec.visible:
                continue
            public = _public_name(spec.label, tool.name)
            if public in registry.routes:
                raise McpError(f"Имя {public} объявлено дважды: префиксы серверов должны быть разными")
            registry.routes[public] = Route(spec.label, tool.name)
            registry.tools_by_server[spec.label].append(public)
            registry.tools.append({
                "name": public,
                "description": f"[{spec.label}] {tool.description}",
                "parameters": tool.input_schema,
            })
    return registry


# Модель видит только запись файла: полный набор filesystem (14 инструментов)
# уводил её от вызова write_file на живом прогоне.
FILESYSTEM_VISIBLE = ("write_file",)


def filesystem_spec(root: Path) -> ServerSpec:
    """Официальный filesystem-сервер через stdio: доступ только к папке root."""
    return ServerSpec(label="filesystem", command=default_server_command(root),
                      visible=FILESYSTEM_VISIBLE)


def tracker_spec(url: str) -> ServerSpec:
    return ServerSpec(label="tracker", url=url)


def chain_spec(url: str) -> ServerSpec:
    return ServerSpec(label="chain", url=url)
