"""Проверки w4t5 без модели и без сети: реестр, маршрутизация, отказ, порядок вызовов.

Серверы заменены фейковыми соединениями в памяти; модель — заглушка, которая
отдаёт заранее заданные вызовы функций по очереди.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import main
from mcp_http_client import McpError, McpTool
from registry import NAME_SEPARATOR, Registry, Route


class FakeServer:
    """Соединение в памяти: отвечает по таблице инструментов и ведёт журнал вызовов."""

    def __init__(self, label: str, tools: dict[str, str]) -> None:
        self.label = label
        self.tools = tools
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.closed = False

    def start(self) -> None:
        return None

    def list_tools(self) -> list[McpTool]:
        return [McpTool(name, f"{name} of {self.label}", {"type": "object", "properties": {}})
                for name in self.tools]

    def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        self.calls.append((name, arguments))
        if name not in self.tools:
            raise McpError(f"Инструмента {name} нет на сервере {self.label}")
        return self.tools[name]

    def close(self) -> None:
        self.closed = True


def public(label: str, tool: str) -> str:
    return f"{label}{NAME_SEPARATOR}{tool}"


def make_registry(*servers: FakeServer, unavailable: dict[str, str] | None = None) -> Registry:
    """Собирает реестр так же, как build_registry: префикс сервера, карта маршрутов."""
    registry = Registry()
    for server in servers:
        registry.connections[server.label] = server
        registry.tools_by_server[server.label] = []
        for tool in server.list_tools():
            name = public(server.label, tool.name)
            registry.routes[name] = Route(server.label, tool.name)
            registry.tools_by_server[server.label].append(name)
            registry.tools.append({"name": name, "description": tool.description,
                                   "parameters": tool.input_schema})
    registry.unavailable.update(unavailable or {})
    return registry


class ScriptedGigaChat:
    """Модель-заглушка: отдаёт сообщения по очереди и запоминает тело каждого запроса."""

    def __init__(self, replies: list[dict[str, Any]]) -> None:
        self.replies = list(replies)
        self.bodies: list[dict[str, Any]] = []

    def chat_messages(self, access_token: Any, body: dict[str, Any]) -> dict[str, Any]:
        self.bodies.append(json.loads(json.dumps(body)))
        message = self.replies.pop(0)
        return {"choices": [{"message": message}], "usage": {"prompt_tokens": 5, "completion_tokens": 1}}


def call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {"role": "assistant", "content": "", "function_call": {"name": name, "arguments": arguments}}


def text(content: str) -> dict[str, Any]:
    return {"role": "assistant", "content": content}


class FlowTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.log = Path(self._dir.name) / "calls.log"

    def tracker(self) -> FakeServer:
        return FakeServer("tracker", {"list_tasks": "[]", "get_task": '{"key": "TR-2"}'})

    def chain(self) -> FakeServer:
        return FakeServer("chain", {"search": '{"result_id": "search-1"}',
                                    "summarize": '{"summary_id": "summary-2"}'})

    def filesystem(self) -> FakeServer:
        return FakeServer("filesystem", {"write_file": "ok"})

    def run_agent(self, registry: Registry, replies: list[dict[str, Any]]) -> tuple[main.AgentRun, ScriptedGigaChat]:
        model = ScriptedGigaChat(replies)
        run = main.run_agent("запрос", model, "GigaChat", registry, self.log)
        return run, model


class RoutingTest(FlowTestCase):
    def test_tools_from_all_servers_get_prefixes(self) -> None:
        registry = make_registry(self.tracker(), self.chain(), self.filesystem())
        names = [tool["name"] for tool in registry.schemas()]
        self.assertIn("tracker__get_task", names)
        self.assertIn("chain__search", names)
        self.assertIn("filesystem__write_file", names)

    def test_prefixed_names_are_valid_function_names(self) -> None:
        registry = make_registry(self.tracker(), self.chain(), self.filesystem())
        for tool in registry.schemas():
            self.assertRegex(tool["name"], r"^[a-zA-Z0-9_]+$")

    def test_same_tool_name_on_two_servers_routes_by_prefix(self) -> None:
        tracker = FakeServer("tracker", {"search": "tracker-result"})
        chain = FakeServer("chain", {"search": "chain-result"})
        registry = make_registry(tracker, chain)
        self.assertEqual(registry.call("tracker__search", {"query": "a"}), "tracker-result")
        self.assertEqual(registry.call("chain__search", {"query": "a"}), "chain-result")
        self.assertEqual(tracker.calls, [("search", {"query": "a"})])
        self.assertEqual(chain.calls, [("search", {"query": "a"})])

    def test_server_of_reads_prefix(self) -> None:
        self.assertEqual(main.server_of("chain__search"), "chain")
        self.assertEqual(main.server_of("search"), "")

    def test_unknown_public_name_is_error(self) -> None:
        registry = make_registry(self.chain())
        with self.assertRaises(McpError):
            registry.call("chain__delete_all", {})

    def test_close_closes_every_connection(self) -> None:
        servers = (self.tracker(), self.chain(), self.filesystem())
        registry = make_registry(*servers)
        registry.close()
        self.assertTrue(all(server.closed for server in servers))
        self.assertEqual(registry.connections, {})


class OutageTest(FlowTestCase):
    def test_unavailable_server_is_not_routed_and_others_work(self) -> None:
        registry = make_registry(self.chain(), unavailable={"tracker": "нет связи"})
        self.assertNotIn("tracker__get_task", [tool["name"] for tool in registry.schemas()])
        self.assertEqual(registry.call("chain__search", {"query": "a"}), '{"result_id": "search-1"}')

    def test_call_to_unavailable_server_reports_outage_without_calling_server(self) -> None:
        tracker = self.tracker()
        registry = make_registry(self.chain(), unavailable={"tracker": "нет связи"})
        registry.connections["tracker"] = tracker
        registry.routes["tracker__get_task"] = Route("tracker", "get_task")
        record = main.call_tool(registry, 1, "tracker__get_task", {"key": "TR-2"}, self.log, "q")
        self.assertEqual(record.status, "unavailable")
        self.assertEqual(tracker.calls, [])

    def test_model_gets_outage_as_error_and_answers_without_result(self) -> None:
        registry = make_registry(self.chain(), unavailable={"tracker": "нет связи"})
        registry.routes["tracker__get_task"] = Route("tracker", "get_task")
        run, model = self.run_agent(registry, [
            call("tracker__get_task", {"key": "TR-2"}),
            text("Трекер недоступен, поэтому исполнителя задачи TR-2 назвать не могу."),
        ])
        self.assertEqual([record.status for record in run.calls], ["unavailable"])
        function_message = model.bodies[1]["messages"][-1]
        self.assertEqual(function_message["role"], "function")
        self.assertIn("error", json.loads(function_message["content"]))
        self.assertIn("недоступен", run.answer)

    def test_notice_names_outage_even_if_model_never_called_tool(self) -> None:
        registry = make_registry(self.chain(), unavailable={"tracker": "нет связи"})
        run, _ = self.run_agent(registry, [text("Данных из трекера нет.")])
        self.assertEqual(run.calls, [])
        notice = main.unavailable_notice(registry)
        self.assertIn("tracker", notice)
        self.assertIn("не входят", notice)

    def test_no_notice_when_all_servers_up(self) -> None:
        self.assertEqual(main.unavailable_notice(make_registry(self.chain())), "")

    def test_all_servers_down_leaves_no_tools(self) -> None:
        registry = make_registry(unavailable={"tracker": "x", "chain": "y", "filesystem": "z"})
        self.assertEqual(registry.schemas(), [])


class OrderTest(FlowTestCase):
    def test_cross_server_flow_runs_in_order(self) -> None:
        registry = make_registry(self.tracker(), self.chain(), self.filesystem())
        run, _ = self.run_agent(registry, [
            call("tracker__list_tasks", {"status": "open"}),
            call("chain__search", {"query": "отчёт"}),
            call("chain__summarize", {"result_id": "search-1"}),
            call("filesystem__write_file", {"path": "report.json", "content": "сводка"}),
            text("Сводка записана в report.json."),
        ])
        self.assertEqual([record.name for record in run.calls], [
            "tracker__list_tasks", "chain__search", "chain__summarize", "filesystem__write_file",
        ])
        self.assertEqual([record.status for record in run.calls], ["ok"] * 4)
        self.assertEqual(run.answer, "Сводка записана в report.json.")

    def test_error_from_tool_is_passed_to_model_not_hidden(self) -> None:
        chain = self.chain()
        registry = make_registry(chain)

        def fail(name: str, arguments: dict[str, Any]) -> str:
            raise McpError("нечего сводить")

        chain.call_tool = fail  # type: ignore[method-assign]
        run, model = self.run_agent(registry, [
            call("chain__summarize", {"result_id": "search-1"}),
            text("Сводку построить не удалось: нечего сводить."),
        ])
        self.assertEqual(run.calls[0].status, "error")
        self.assertIn("нечего сводить", json.loads(model.bodies[1]["messages"][-1]["content"])["error"])

    def test_every_call_is_written_to_journal_with_server(self) -> None:
        registry = make_registry(self.tracker(), self.chain())
        self.run_agent(registry, [call("chain__search", {"query": "a"}), text("ok")])
        entries = [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([(entry["tool"], entry["server"], entry["status"]) for entry in entries],
                         [("chain__search", "chain", "ok")])

    def test_unknown_tool_name_is_error_not_crash(self) -> None:
        registry = make_registry(self.chain())
        run, _ = self.run_agent(registry, [call("chain__delete_all", {}), text("Такого инструмента нет.")])
        self.assertEqual(run.calls[0].status, "error")

    def test_model_request_contains_schemas_of_all_servers(self) -> None:
        registry = make_registry(self.tracker(), self.chain(), self.filesystem())
        _, model = self.run_agent(registry, [text("готово")])
        names = {fn["name"] for fn in model.bodies[0]["functions"]}
        self.assertTrue({"tracker__get_task", "chain__search", "filesystem__write_file"} <= names)


if __name__ == "__main__":
    unittest.main()
