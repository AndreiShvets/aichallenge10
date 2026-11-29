"""Проверки w4t4 без модели и без сети: инструменты, ссылки, остановка, сбои, цикл агента.

Цикл агента гоняется на заглушке модели, которая отдаёт заранее заданные
ответы, и на настоящем обработчике сервера в памяти — без HTTP.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import main
from mcp_http_client import McpError, McpTool
from server import Services, handle_message
from tracker import Tracker


class InMemoryMcp:
    """Клиент, который вызывает обработчик сервера напрямую и поднимает McpError на isError."""

    def __init__(self, services: Services) -> None:
        self.services = services

    def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        response = handle_message(self.services, {
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        })
        result = response["result"]
        text = result["content"][0]["text"]
        if result["isError"]:
            raise McpError(text)
        return text


class ScriptedGigaChat:
    """Модель-заглушка: отдаёт сообщения по очереди и считает запросы."""

    def __init__(self, replies: list[dict[str, Any]]) -> None:
        self.replies = list(replies)
        self.requests = 0

    def chat_messages(self, access_token: Any, body: dict[str, Any]) -> dict[str, Any]:
        self.requests += 1
        message = self.replies.pop(0)
        return {"choices": [{"message": message}], "usage": {"prompt_tokens": 5, "completion_tokens": 1}}


def call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {"role": "assistant", "content": "", "function_call": {"name": name, "arguments": arguments}}


def text(content: str) -> dict[str, Any]:
    return {"role": "assistant", "content": content}


TOOLS = [McpTool(name, name, {"type": "object", "properties": {}}) for name in main.CHAIN]


class ChainTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.root = Path(self._dir.name)
        self.log = self.root / "calls.log"

    def services(self, **flags: Any) -> Services:
        return Services(Tracker(), sandbox=self.root / "sandbox", **flags)

    def run_agent(self, services: Services, replies: list[dict[str, Any]]) -> tuple[main.ChainRun, ScriptedGigaChat]:
        model = ScriptedGigaChat(replies)
        run = main.run_chain("запрос", model, "GigaChat", InMemoryMcp(services), TOOLS, self.log)
        return run, model


class ToolsTest(ChainTestCase):
    def test_search_returns_reference_not_text_payload(self) -> None:
        services = self.services()
        reply = json.loads(InMemoryMcp(services).call_tool("search", {"query": "отчёт"}))
        self.assertEqual(reply["result_id"], "search-1")
        self.assertEqual(reply["count"], 2)

    def test_summarize_takes_reference_from_search(self) -> None:
        services = self.services()
        mcp = InMemoryMcp(services)
        mcp.call_tool("search", {"query": "отчёт"})
        summary = json.loads(mcp.call_tool("summarize", {"result_id": "search-1"}))
        self.assertEqual(summary["summary_id"], "summary-2")
        self.assertEqual(summary["keys"], ["TR-1", "TR-4"])
        self.assertEqual(summary["by_status"], {"open": 1, "done": 1})

    def test_save_writes_summary_into_sandbox(self) -> None:
        services = self.services()
        mcp = InMemoryMcp(services)
        mcp.call_tool("search", {"query": "отчёт"})
        mcp.call_tool("summarize", {"result_id": "search-1"})
        saved = json.loads(mcp.call_tool("saveToFile", {"summary_id": "summary-2", "name": "r.json"}))
        self.assertEqual(saved["file"], "r.json")
        stored = json.loads((services.sandbox / "r.json").read_text(encoding="utf-8"))
        self.assertEqual(stored["keys"], ["TR-1", "TR-4"])

    def test_save_rejects_path_outside_sandbox(self) -> None:
        services = self.services()
        mcp = InMemoryMcp(services)
        mcp.call_tool("search", {"query": "отчёт"})
        mcp.call_tool("summarize", {"result_id": "search-1"})
        with self.assertRaises(McpError):
            mcp.call_tool("saveToFile", {"summary_id": "summary-2", "name": "../escape.json"})
        self.assertFalse((self.root / "escape.json").exists())


class ReferenceTest(ChainTestCase):
    def test_unknown_reference_is_error(self) -> None:
        with self.assertRaises(McpError):
            InMemoryMcp(self.services()).call_tool("summarize", {"result_id": "search-9"})

    def test_reference_of_wrong_kind_is_error(self) -> None:
        mcp = InMemoryMcp(self.services())
        mcp.call_tool("search", {"query": "отчёт"})
        mcp.call_tool("summarize", {"result_id": "search-1"})
        with self.assertRaises(McpError):
            mcp.call_tool("summarize", {"result_id": "summary-2"})

    def test_empty_query_is_error(self) -> None:
        with self.assertRaises(McpError):
            InMemoryMcp(self.services()).call_tool("search", {"query": "   "})


class EmptyAndFailureTest(ChainTestCase):
    def test_empty_search_is_flagged_not_error(self) -> None:
        reply = json.loads(InMemoryMcp(self.services(empty_search=True)).call_tool(
            "search", {"query": "отчёт"}))
        self.assertTrue(reply["empty"])
        self.assertEqual(reply["count"], 0)

    def test_summarize_of_empty_result_is_error(self) -> None:
        services = self.services(empty_search=True)
        mcp = InMemoryMcp(services)
        mcp.call_tool("search", {"query": "отчёт"})
        with self.assertRaises(McpError):
            mcp.call_tool("summarize", {"result_id": "search-1"})

    def test_fail_flag_makes_named_tool_error(self) -> None:
        mcp = InMemoryMcp(self.services(fail="summarize"))
        mcp.call_tool("search", {"query": "отчёт"})
        with self.assertRaises(McpError):
            mcp.call_tool("summarize", {"result_id": "search-1"})


class ChainStopTest(ChainTestCase):
    def test_full_chain_completes_and_returns_answer(self) -> None:
        services = self.services()
        run, model = self.run_agent(services, [
            call("search", {"query": "отчёт"}),
            call("summarize", {"result_id": "search-1"}),
            call("saveToFile", {"summary_id": "summary-2", "name": "r.json"}),
            text("Сводка сохранена в r.json."),
        ])
        self.assertTrue(run.completed)
        self.assertEqual(run.answer, "Сводка сохранена в r.json.")
        self.assertEqual(run.model_calls, 4)
        self.assertTrue((services.sandbox / "r.json").is_file())

    def test_empty_search_stops_chain_without_next_tool(self) -> None:
        run, model = self.run_agent(self.services(empty_search=True), [
            call("search", {"query": "zzz"}),
            call("summarize", {"result_id": "search-1"}),
        ])
        self.assertIsNotNone(run.stop)
        self.assertEqual(run.stop.tool, "search")
        self.assertEqual(run.stop.status, "empty")
        self.assertEqual(len(run.steps), 1)
        self.assertEqual(model.requests, 1)
        self.assertEqual(run.answer, "")
        self.assertFalse(run.completed)

    def test_failed_summarize_stops_chain_and_skips_save(self) -> None:
        services = self.services(fail="summarize")
        run, model = self.run_agent(services, [
            call("search", {"query": "отчёт"}),
            call("summarize", {"result_id": "search-1"}),
            call("saveToFile", {"summary_id": "summary-1", "name": "r.json"}),
        ])
        self.assertEqual(run.stop.tool, "summarize")
        self.assertEqual(run.stop.status, "error")
        self.assertEqual([step.tool for step in run.steps], ["search", "summarize"])
        self.assertFalse((services.sandbox / "r.json").exists())
        self.assertEqual(model.requests, 2)

    def test_model_skipping_a_step_is_refused_and_stops(self) -> None:
        services = self.services()
        run, _ = self.run_agent(services, [
            call("saveToFile", {"summary_id": "summary-1", "name": "x.json"}),
        ])
        self.assertEqual(run.stop.status, "refused")
        self.assertIn("search", run.stop.text)
        self.assertFalse((services.sandbox / "x.json").exists())

    def test_unknown_function_is_refused(self) -> None:
        run, _ = self.run_agent(self.services(), [call("delete_all", {})])
        self.assertEqual(run.stop.status, "refused")
        self.assertIn("delete_all", run.stop.text)

    def test_non_object_arguments_are_refused(self) -> None:
        run, _ = self.run_agent(self.services(), [
            {"role": "assistant", "content": "", "function_call": {"name": "search", "arguments": "query"}},
        ])
        self.assertEqual(run.stop.status, "refused")

    def test_model_without_tools_answers_directly(self) -> None:
        run, _ = self.run_agent(self.services(), [text("Не знаю, что искать.")])
        self.assertEqual(run.steps, [])
        self.assertEqual(run.answer, "Не знаю, что искать.")
        self.assertIsNone(run.stop)
        self.assertFalse(run.completed)

    def test_every_step_is_written_to_journal(self) -> None:
        self.run_agent(self.services(empty_search=True), [call("search", {"query": "zzz"})])
        entries = [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([(entry["tool"], entry["status"]) for entry in entries], [("search", "empty")])


class ReportTest(ChainTestCase):
    def test_report_names_the_step_where_chain_stopped(self) -> None:
        run, _ = self.run_agent(self.services(fail="summarize"), [
            call("search", {"query": "отчёт"}),
            call("summarize", {"result_id": "search-1"}),
        ])
        report = self.capture_report(run)
        self.assertIn("Цепочка остановлена на шаге 2 (summarize).", report)
        self.assertIn("Результат не сформирован", report)
        self.assertNotIn("Ответ:", report)

    def test_completed_report_shows_answer(self) -> None:
        run, _ = self.run_agent(self.services(), [
            call("search", {"query": "отчёт"}),
            call("summarize", {"result_id": "search-1"}),
            call("saveToFile", {"summary_id": "summary-2", "name": "r.json"}),
            text("Готово."),
        ])
        report = self.capture_report(run)
        self.assertIn("Цепочка завершена: 3 из 3 шагов.", report)
        self.assertIn("Ответ: Готово.", report)

    def capture_report(self, run: main.ChainRun) -> str:
        import contextlib
        import io
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            main.print_run(run)
        return buffer.getvalue()


if __name__ == "__main__":
    unittest.main()
