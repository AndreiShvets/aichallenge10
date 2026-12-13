"""Проверка стенда без обращения к модели: шаблоны, замеры, матрица вариантов, полный путь прогона.

Модель подменяется заглушкой: ответ и пик памяти задаются заранее.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import io
import json
import tempfile
import time
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

import bench
import llm
import metrics
import rag
from bench import AppError, Row, summarize
from llm import Backend, Completion
from metrics import RamSampler
from ollama_client import OllamaClient
from retrieval import Chunk
from verify import Quote

# Отпечаток промпта w6t3: базовый шаблон обязан совпадать с ним, иначе сравнение с прошлой задачей нечестно.
W6T3_INSTRUCTIONS_SHA = "adef7582d90fa6b3"
GIB = 1024 ** 3


def chunk(chunk_id: str, text: str, source: str = "doc.md") -> Chunk:
    return Chunk(chunk_id, source, "Раздел", text, [])


FIRST = chunk("a:1", "Сервер chain слушает порт 8765.")
FITTED = [rag.Fitted(FIRST)]
QUESTION = "Какой порт у chain?"


def good() -> str:
    return json.dumps({"found": True, "answer": "8765", "sources": [{"n": 1, "quote": "порт 8765"}]},
                      ensure_ascii=False)


@dataclass
class Script:
    """Ответы модели по попыткам; последний повторяется, если попыток оказалось больше."""

    texts: tuple[str, ...]
    calls: int = 0
    schema: dict[str, Any] | None = None

    def complete(self, prompt: str) -> Completion:
        self.calls += 1
        return Completion(text=self.texts[min(self.calls - 1, len(self.texts) - 1)], prompt_tokens=100,
                          completion_tokens=40, seconds=3.0, first_token_seconds=2.0, prompt_seconds=1.0,
                          generation_seconds=2.0, load_seconds=0.5 if self.calls == 1 else 0.0, finish_reason="stop")


def run(script: Script, prompts: list[str] | None = None, template: str = "base",
        max_retries: int = 2) -> rag.RagAnswer:
    def complete(backend: Backend, prompt: str, schema: dict[str, Any] | None) -> Completion:
        if prompts is not None:
            prompts.append(prompt)
        script.schema = schema
        return script.complete(prompt)

    with patch.object(rag, "complete", complete):
        return rag.ask(Backend("stub"), QUESTION, FITTED, max_retries, template)


class StubOllama:
    """Клиент Ollama без сервера: отвечает на всё, что стенд спрашивает у настоящего."""

    def __init__(self) -> None:
        self.loaded: list[str] = []
        self.unloaded: list[str] = []
        self.installed: list[str] = []

    def list_models(self) -> list[str]:
        return list(self.installed)

    def loaded_models(self) -> list[str]:
        return list(self.loaded)

    def unload(self, model: str) -> None:
        self.unloaded.append(model)
        self.loaded = [name for name in self.loaded if name != model]

    def memory_gb(self, model: str) -> float:
        return 1.5

    def model_info(self, model: str) -> dict[str, Any]:
        return {"file_gb": 1.25, "quantization": "Q4_K_M", "parameters": "1.2B", "context_length": 8192}


def question_row(index: int, correct: bool, **extra: Any) -> Row:
    values: dict[str, Any] = dict(kind="question", question_id=index, qtype="одиночный", question="q",
                                  answer="8765" if correct else "нет", refused=not correct,
                                  has_sources=correct, quotes_total=int(correct), quotes_verified=int(correct),
                                  fact_in_answer=correct, fabricated=None, valid=True, format_ok_first_try=True,
                                  format_failed=False, retries=0, attempts=1, completion_tokens=40,
                                  generation_seconds=4.0, prompt_tokens=100, prompt_seconds=4.0,
                                  first_token_seconds=2.0, seconds=3.0)
    values.update(extra)
    return Row(**values)


def fake_answer(question: bench.Question, cold: bool) -> rag.RagAnswer:
    found = question.kind == "question"
    return rag.RagAnswer(
        text="8765" if found else rag.DONT_KNOW_REPLY, found=found, refused=not found,
        quotes=[Quote("doc.md", "Раздел", "a:1", "порт 8765", True)] if found else [],
        valid=True, format_failed=False, retries=0, attempts=1, errors=[],
        prompt_tokens=100, completion_tokens=40, seconds=3.0, first_attempt_seconds=3.0, prompt_seconds=1.0,
        prompt_chars=270, prompt_tokens_est=100, context_tokens=100, truncated=False,
        first_token_seconds=6.0 if cold else 2.0, generation_seconds=2.0, load_seconds=4.0 if cold else 0.0,
        attempt_log=[{"errors": [], "prompt_tokens": 100, "prompt_seconds": 1.0}])


def write_run(folder: Path, key: str, correct: int, seed: int = 42) -> Path:
    """Файл прогона с нужным числом верных ответов: сводка в файле пересчитывается из строк."""
    variant = bench.VARIANT_BY_KEY[key]
    rows = [question_row(index, index <= correct, ram_gb=2.0, ps_gb=1.5) for index in range(1, 11)]
    path = folder / f"w6t4_{key}_s{seed}_2000-01-01_00-00-00.json"
    bench.save(rows, summarize(rows), {"key": key, "label": variant.label, "axes": list(variant.axes),
                                       "model": variant.model, "num_ctx": variant.num_ctx,
                                       "context_level": variant.level, "template": variant.template, "seed": seed,
                                       "file_gb": 4.7, "quantization": "Q4_K_M", "parameters": "7.6B",
                                       "context_length": 32768}, path)
    return path


class TemplateTest(unittest.TestCase):
    def test_base_prompt_is_the_w6t3_prompt(self) -> None:
        self.assertEqual(hashlib.sha256(rag.INSTRUCTIONS.encode()).hexdigest()[:16], W6T3_INSTRUCTIONS_SHA)

    def test_every_template_keeps_fragments_and_question_at_the_end(self) -> None:
        for name in rag.TEMPLATE_NAMES:
            with self.subTest(template=name):
                prompt = rag.build_answer_prompt(QUESTION, FITTED, name)
                self.assertIn("[1] Источник: doc.md | раздел: Раздел", prompt)
                self.assertIn("порт 8765", prompt)
                self.assertTrue(prompt.endswith(f"Вопрос: {QUESTION}"))

    def test_quote_first_orders_sources_before_answer(self) -> None:
        self.assertEqual(list(rag.answer_schema("quote_first")["properties"]), ["found", "sources", "answer"])
        self.assertEqual(rag.answer_schema("quote_first")["required"], ["found", "sources", "answer"])
        self.assertEqual(list(rag.answer_schema()["properties"]), ["found", "answer", "sources"])

    def test_templates_differ_in_the_intended_way(self) -> None:
        prompts = {name: rag.build_answer_prompt(QUESTION, FITTED, name) for name in rag.TEMPLATE_NAMES}
        self.assertIn("9000", prompts["fewshot"])
        self.assertLess(len(prompts["short"]), len(prompts["base"]))
        self.assertGreater(len(prompts["fewshot"]), len(prompts["base"]))
        self.assertIn("Сначала выпиши цитаты", prompts["quote_first"])

    def test_unknown_template_is_an_error(self) -> None:
        with self.assertRaises(rag.RagError):
            rag.build_answer_prompt(QUESTION, FITTED, "magic")


class AskTest(unittest.TestCase):
    def test_metrics_are_carried_to_the_answer(self) -> None:
        script = Script((good(),))
        answer = run(script)
        self.assertTrue(answer.valid)
        self.assertEqual(answer.retries, 0)
        self.assertEqual(answer.first_token_seconds, 2.0)
        self.assertEqual(answer.tokens_per_s, 20.0)
        self.assertEqual(answer.load_seconds, 0.5)  # первая попытка платит за загрузку

    def test_retry_adds_generation_time_and_keeps_first_token_of_first_attempt(self) -> None:
        script = Script(('{"found": true, "answer": "8765", "sources": []}', good()))
        answer = run(script)
        self.assertEqual(answer.retries, 1)
        self.assertEqual(answer.generation_seconds, 4.0)
        self.assertEqual(answer.first_token_seconds, 2.0)
        self.assertEqual(script.calls, 2)

    def test_truncation_follows_the_window_not_the_output_limit(self) -> None:
        fitted = [rag.Fitted(chunk(f"a:{index}", "Текст фрагмента. " * 30)) for index in range(4)]
        size = rag.estimate_tokens(rag.build_answer_prompt(QUESTION, fitted))
        self.assertGreater(size, 300)  # достаточно длинный промпт, чтобы проверка была содержательной

        def complete(backend: Backend, prompt: str, schema: dict[str, Any] | None) -> Completion:
            return Script((good(),)).complete(prompt)

        with patch.object(rag, "complete", complete):
            over = rag.ask(Backend("stub", num_ctx=size + 5, max_tokens=700), QUESTION, fitted)
            under = rag.ask(Backend("stub", num_ctx=size - 5, max_tokens=700), QUESTION, fitted)
        # Промпт, вмещающийся в окно, Ollama не режет, даже если лимит ответа в окно не влезает.
        self.assertFalse(over.truncated)
        self.assertTrue(under.truncated)

    def test_template_selects_schema(self) -> None:
        script = Script((good(),))
        run(script, template="quote_first")
        assert script.schema is not None
        self.assertEqual(script.schema["required"], ["found", "sources", "answer"])


class MetricsTest(unittest.TestCase):
    def test_sampler_keeps_the_peak(self) -> None:
        readings = [GIB, 2 * GIB, 1.5 * GIB]
        calls = []

        def read() -> int:
            calls.append(1)
            return readings[min(len(calls) - 1, len(readings) - 1)]

        with patch.object(metrics, "runner_rss_bytes", read), patch.object(metrics, "SAMPLE_INTERVAL", 0.001):
            sampler = RamSampler()
            sampler.start()
            # Пока поток не сделал несколько выборок, останавливать рано: пик должен быть между ними.
            while len(calls) < 5:
                time.sleep(0.001)
            sampler.stop()
        self.assertEqual(sampler.peak_gb, 2.0)
        self.assertIsNone(RamSampler().peak_gb)

    def test_summary_aggregates_speed_and_split_cold_from_warm(self) -> None:
        rows = [question_row(1, True, generation_seconds=4.0, prompt_seconds=2.0, first_token_seconds=6.0,
                             load_seconds=4.0, cold=True, seconds=5.0, ram_gb=2.0, ps_gb=1.5,
                             attempt_log=[{"prompt_tokens": 100, "prompt_seconds": 2.0},
                                          {"prompt_tokens": 140, "prompt_seconds": 0.5}]),
                question_row(2, False, completion_tokens=20, generation_seconds=4.0, prompt_seconds=4.0,
                              first_token_seconds=2.0, seconds=3.0, ram_gb=1.0, ps_gb=1.5),
                Row("trap", 101, "—", "t", rag.DONT_KNOW_REPLY, True, False, 0, 0, None, False, True, True, False,
                    0, 1, completion_tokens=20, generation_seconds=2.0, first_token_seconds=3.0, seconds=2.0)]
        summary = summarize(rows)
        self.assertEqual(summary["fact_correct"], 1)
        self.assertEqual(summary["tokens_per_s"], 8.0)  # 80 токенов за 10 секунд генерации
        # 100 токенов за 2 секунды первой попытки; повтор из кэша (140 за 0,5 с) в расчёт не входит.
        self.assertEqual(summary["prompt_tokens_per_s"], 50.0)
        self.assertEqual(summary["ttft_cold"], 6.0)
        self.assertEqual(summary["ttft_warm_median"], 2.0)  # ловушка в медиану не входит
        self.assertEqual(summary["load_seconds"], 4.0)
        self.assertEqual(summary["ram_gb"], 2.0)
        self.assertEqual(summary["traps_refused"], 1)

    def test_error_rows_do_not_count_as_answers(self) -> None:
        row = bench.error_row(bench.Question(1, "question", "q", None, []), [], 4096, "нет связи")
        summary = summarize([row])
        self.assertEqual((summary["questions"], summary["fact_correct"], summary["errors"]), (0, 0, 1))


class ClientTest(unittest.TestCase):
    FINAL = {"done": True, "done_reason": "stop", "prompt_eval_count": 10,
             "prompt_eval_duration": 2_000_000_000, "eval_count": 4, "eval_duration": 1_000_000_000,
             "load_duration": 500_000_000}

    def _client_with_lines(self, chunks: list[dict[str, Any]]) -> tuple[OllamaClient, list[dict[str, Any]]]:
        client = OllamaClient()
        bodies: list[dict[str, Any]] = []

        def lines(path: str, body: dict[str, Any], token: object) -> Any:
            bodies.append(body)
            yield from chunks

        client._lines = lines  # type: ignore[method-assign]
        return client, bodies

    def test_stream_is_assembled_and_timed(self) -> None:
        client, bodies = self._client_with_lines([
            {"message": {"role": "assistant", "content": ""}},
            {"message": {"role": "assistant", "content": '{"found"'}},
            {"message": {"role": "assistant", "content": ': true}'}},
            dict(self.FINAL)])
        data = client.structured("m:1b", "промпт", {"type": "object"}, 4096, 700, seed=42, think=False)
        self.assertEqual(data["message"]["content"], '{"found": true}')
        self.assertGreaterEqual(data["first_token_seconds"], 0.0)
        body = bodies[0]
        self.assertTrue(body["stream"])
        self.assertEqual(body["format"], {"type": "object"})
        self.assertEqual(body["options"], {"temperature": 0, "num_predict": 700, "num_ctx": 4096, "seed": 42})
        self.assertIs(body["think"], False)

    def test_seed_and_think_are_omitted_unless_asked(self) -> None:
        client, bodies = self._client_with_lines([{"message": {"content": "ok"}}, dict(self.FINAL)])
        client.structured("m:1b", "промпт", None, 2048, 50)
        body = bodies[0]
        self.assertNotIn("seed", body["options"])
        self.assertNotIn("think", body)
        self.assertNotIn("format", body)

    def test_completion_from_server_counters(self) -> None:
        client, _ = self._client_with_lines([{"message": {"content": '{"a": 1}'}}, dict(self.FINAL)])
        result = llm.complete(Backend("m:1b", client, 4096, 700, 42, None), "промпт", {"type": "object"})
        self.assertEqual(result.text, '{"a": 1}')
        self.assertEqual(result.tokens_per_s, 4.0)
        self.assertEqual(result.load_seconds, 0.5)

    def test_model_info_comes_from_tags_and_show(self) -> None:
        client = OllamaClient()
        client._json = lambda method, path: {"models": [{"name": "m:1b", "size": GIB}]}  # type: ignore[method-assign]
        client._json_post = lambda path, body: {"details": {"quantization_level": "Q8_0",  # type: ignore[method-assign]
                                                            "parameter_size": "3.2B", "context_length": 131072}}
        self.assertEqual(client.model_info("m:1b"), {"file_gb": 1.0, "quantization": "Q8_0", "parameters": "3.2B",
                                                     "context_length": 131072})


class MatrixTest(unittest.TestCase):
    def test_keys_are_unique_and_every_axis_is_filled(self) -> None:
        keys = [variant.key for variant in bench.VARIANTS]
        self.assertEqual(len(keys), len(set(keys)))
        for axis in bench.AXES:
            self.assertTrue(any(axis in variant.axes for variant in bench.VARIANTS), axis)

    def test_axes_have_their_variants(self) -> None:
        quant = [variant.key for variant in bench.select_variants(["quant"], [])]
        self.assertEqual(quant, ["l3-q4", "l3-q8", "q7-q2", "q7-q3", "q7-q4", "q7-q8", "c14-q2", "c14-q3", "c14-q4"])
        size = [variant.key for variant in bench.select_variants(["size"], [])]
        self.assertEqual(size, ["l3-q4", "q7-q4", "coder7-q4", "q3-8b", "c14-q4"])
        window = [variant.num_ctx for variant in bench.select_variants(["window"], [])]
        self.assertEqual(window, [1024, 4096, 8192, 1024, 2048])
        templates = bench.select_variants(["template"], [])
        self.assertEqual([variant.key for variant in templates],
                         ["q7-base", "q7-quote_first", "q7-short", "q7-fewshot",
                          "l3-base", "l3-quote_first", "l3-short", "l3-fewshot"])
        self.assertTrue(all(variant.traps and variant.level == "500" for variant in templates))

    def test_quant_axis_runs_two_passes_and_qwen3_has_thinking_off(self) -> None:
        two_passes = [variant for variant in bench.select_variants(["quant"], []) if not variant.key.startswith("c14")]
        self.assertTrue(all(len(variant.seeds) == 2 for variant in two_passes))
        qwen3 = bench.VARIANT_BY_KEY["q3-8b"]
        self.assertIs(qwen3.think, False)
        self.assertTrue(all(variant.think is None for variant in bench.VARIANTS if variant.key != "q3-8b"))

    def test_reference_keys_exist(self) -> None:
        for axis in bench.AXES:
            for variant in bench.VARIANTS:
                if axis in variant.axes:
                    self.assertIn(bench.reference_key(axis, {"data": {"key": variant.key}}), bench.VARIANT_BY_KEY)

    def test_selection_and_errors(self) -> None:
        self.assertEqual([variant.key for variant in bench.select_variants([], ["q7-q8", "l3-q4"])], ["q7-q8", "l3-q4"])
        self.assertEqual(bench.select_variants(["template"], ["q7-q8"]), ())
        with self.assertRaises(AppError):
            bench.select_variants(["price"], [])
        with self.assertRaises(AppError):
            bench.select_variants([], ["q7-q9"])


class ArgsTest(unittest.TestCase):
    def test_both_flag_forms_and_defaults(self) -> None:
        options = bench.parse_args(["--axis=quant", "--count", "2", "--out", "/tmp/w6t4_test"])
        self.assertEqual([variant.key for variant in options.variants][:1], ["l3-q4"])
        self.assertEqual((options.count, options.seed, options.retries), (2, None, rag.DEFAULT_RETRIES))
        self.assertEqual(options.out_dir, Path("/tmp/w6t4_test"))

    def test_variant_and_seed_override(self) -> None:
        options = bench.parse_args(["--variant", "q7-q8,win-4096", "--seed", "7"])
        self.assertEqual([variant.key for variant in options.variants], ["q7-q8", "win-4096"])
        self.assertEqual(options.seed, 7)

    def test_compare_takes_files_and_table_takes_dir(self) -> None:
        options = bench.parse_args(["compare", "results/a.json", "--out", "x"])
        self.assertEqual(options.files, (Path("results/a.json"),))
        self.assertEqual(bench.parse_args(["table", "--dir", "y"]).dir_path, Path("y"))
        with self.assertRaises(AppError):
            bench.parse_args(["table", "results/a.json"])

    def test_unknown_and_misplaced_arguments(self) -> None:
        for argv in (["--boost"], ["--axis", "quant", "--axis", "size"], ["list", "--seed", "7"],
                     ["--count", "0"], ["--count", "x"], ["--axis", "price"], ["--variant", "nope"]):
            with self.subTest(argv=argv), self.assertRaises(AppError):
                bench.parse_args(argv)

    def test_main_reports_bad_variant_with_exit_code(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(bench.main(["--variant", "nope"]), 1)
        self.assertIn("Вариант «nope» не известен", err.getvalue())


class RunTest(unittest.TestCase):
    def _run_variants(self, folder: Path, ollama: StubOllama) -> tuple[list[Path], list[str]]:
        questions = bench.load_questions(bench.QUESTIONS_FILE, "question")[:2]
        traps = bench.load_questions(bench.TRAPS_FILE, "trap")[:1]
        examples = questions + traps
        hits = {question.id: [FIRST] for question in examples}
        by_text = {question.question: question for question in examples}
        templates: list[str] = []
        state = {"calls": 0}

        def fake(backend: Backend, text: str, fitted: list[rag.Fitted], retries: int, template: str) -> rag.RagAnswer:
            state["calls"] += 1
            templates.append(template)
            return fake_answer(by_text[text], cold=state["calls"] == 1)

        paths = []
        for key, seed in (("q7-base", 42), ("q7-quote_first", 42), ("win-4096", 42)):
            variant = bench.VARIANT_BY_KEY[key]
            state["calls"] = 0
            ollama.loaded = [variant.model]
            options = bench.Options((variant,), seed, 2, 2, 700, "", folder, folder, ())
            with patch.object(bench, "ask", fake), \
                    patch.object(metrics, "runner_rss_bytes", lambda: 2 * GIB), \
                    patch.object(metrics, "SAMPLE_INTERVAL", 0.001), contextlib.redirect_stdout(io.StringIO()):
                rows, summary, path = bench.run_variant(variant, seed, examples, hits, ollama, options)
            self.assertEqual(summary["errors"], 0)
            self.assertEqual(summary["ttft_cold"], 6.0)
            self.assertEqual(summary["ttft_warm_median"], 2.0)
            self.assertEqual(summary["prompt_tokens_per_s"], 100.0)
            self.assertTrue(all(row.ram_gb == 2.0 and row.ps_gb == 1.5 for row in rows))
            paths.append(path)
        return paths, templates

    def test_run_variant_writes_results_and_unloads_for_cold_start(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            folder_path = Path(folder)
            ollama = StubOllama()
            paths, templates = self._run_variants(folder_path, ollama)
            data = json.loads(paths[0].read_text(encoding="utf-8"))
            self.assertEqual((data["model"], data["quantization"], data["template"]), ("qwen2.5:7b", "Q4_K_M", "base"))
            self.assertEqual(len(data["rows"]), 3)
            self.assertTrue(paths[0].with_suffix(".csv").is_file())
        self.assertEqual(templates, ["base", "base", "base", "quote_first", "quote_first", "quote_first",
                                     "base", "base", "base"])
        self.assertEqual(ollama.unloaded.count("qwen2.5:7b"), 3)

    def test_compare_and_table_print_every_axis_of_the_runs(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            folder_path = Path(folder)
            paths, _ = self._run_variants(folder_path, StubOllama())
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                bench.compare(paths, bench.print_table)
                bench.table(folder_path, bench.print_table)
            with self.assertRaises(AppError):
                bench.table(folder_path / "empty", bench.print_table)
        text = out.getvalue()
        for needle in ("Ось «template»", "Ось «window»", "Δ верных к базовому", "quote_first", "1-й токен", "RAM, ГБ"):
            self.assertIn(needle, text)
        self.assertNotIn("Ось «quant»", text)

    def test_table_columns_match_rows(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            folder_path = Path(folder)
            for key, correct, seed in (("l3-q4", 4, 42), ("l3-q8", 5, 42), ("q7-q2", 5, 42), ("q7-q3", 6, 42),
                                       ("q7-q4", 6, 42), ("q7-q8", 6, 42), ("q7-q4", 5, 7), ("q7-q8", 6, 7),
                                       ("c14-q2", 3, 42), ("c14-q3", 3, 42), ("c14-q4", 3, 42),
                                       ("coder7-q4", 5, 42), ("q3-8b", 5, 42), ("win-1024", 2, 42),
                                       ("win-8192", 6, 42), ("q7-short", 6, 42), ("l3-base", 4, 42), ("l3-fewshot", 3, 42)):
                write_run(folder_path, key, correct, seed)
            paths = sorted(folder_path.glob("w6t4_*.json"))
            entries = bench._entries(paths)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                bench.table(folder_path, bench.print_table)
            for axis in bench.AXES:
                headers, rows = bench.axis_table(axis, [entry for entry in entries if axis in entry["data"]["axes"]])
                with self.subTest(axis=axis):
                    self.assertTrue(rows)
                    self.assertTrue(all(len(row) == len(headers) for row in rows), (headers, rows))
        text = out.getvalue()
        # Δ считается против Q4 той же модели и того же seed: у 3B Q8 плюс один, у 7B Q2 минус один.
        quant = text.split("Ось «size»")[0]
        self.assertIn("llama3.2:3b Q8_0", quant)
        self.assertRegex(quant, r"llama3\.2:3b Q8_0\s+42\s+\+1")
        self.assertRegex(quant, r"qwen2\.5:7b Q2_K\s+42\s+-1")
        self.assertRegex(quant, r"qwen2\.5:7b Q4_K_M\s+7\s+—")
        self.assertRegex(text, r"qwen2\.5:7b, окно 1024, полный контекст\s+1024\s+full\s+0\s+2 из 10")
        self.assertRegex(text, r"llama3\.2:3b\s+fewshot\s+3 из 10\s+-1")

    def test_run_retrieves_each_example_once_and_only_the_requested_ones(self) -> None:
        asked: list[str] = []
        ollama = StubOllama()
        ollama.installed = [bench.Q7, bench.L3]
        ollama.loaded = [bench.EMBED_MODEL]

        def retrieve(question: str, chunks: list[Chunk], bm25: object, client: object) -> list[Chunk]:
            asked.append(question)
            return [FIRST]

        variants = (bench.VARIANT_BY_KEY["q7-q4"], bench.VARIANT_BY_KEY["l3-base"])
        with tempfile.TemporaryDirectory() as folder:
            folder_path = Path(folder)
            # seed задан явно: у q7-q4 один проход вместо двух; --count 1 — по вопросу и ловушке.
            options = bench.Options(variants, 42, 1, 2, 700, "", folder_path, folder_path, ())
            by_text = {question.question: question for kind, path in (("question", bench.QUESTIONS_FILE),
                                                                     ("trap", bench.TRAPS_FILE))
                       for question in bench.load_questions(path, kind)}

            def fake(backend: Backend, text: str, fitted: list[rag.Fitted], retries: int, template: str) -> rag.RagAnswer:
                return fake_answer(by_text[text], cold=False)

            with patch.object(bench, "OllamaClient", lambda *args: ollama), \
                    patch.object(bench, "load_chunks", lambda strategy: [FIRST]), \
                    patch.object(bench, "Bm25Index", lambda chunks: None), \
                    patch.object(bench, "retrieve", retrieve), patch.object(bench, "ask", fake), \
                    patch.object(metrics, "runner_rss_bytes", lambda: GIB), \
                    patch.object(metrics, "SAMPLE_INTERVAL", 0.001), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(bench.run(options), 0)
                self.assertEqual(len(list(folder_path.glob("*.json"))), 2)
                # Повтор с --skip-done не тратит модель на готовые прогоны.
                before = sorted(path.stat().st_mtime_ns for path in folder_path.glob("*.json"))
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    self.assertEqual(bench.run(dataclasses.replace(options, skip_done=True)), 0)
                self.assertIn("Пропущено готовых прогонов: 2", out.getvalue())
                self.assertEqual(sorted(path.stat().st_mtime_ns for path in folder_path.glob("*.json")), before)
                # Неполный файл готовым не считается: прогон повторяется и пишется в новый файл.
                first = sorted(folder_path.glob("w6t4_q7-q4_*.json"))[0]
                data = json.loads(first.read_text(encoding="utf-8"))
                data["rows"] = []
                first.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(bench.run(dataclasses.replace(options, skip_done=True)), 0)
                self.assertEqual(len(list(folder_path.glob("w6t4_q7-q4_*.json"))), 2)
                self.assertEqual(len(asked), 3)  # повторился только один вопрос одного варианта
            missing = bench.Options((bench.VARIANT_BY_KEY["c14-q4"],), None, 1, 2, 700, "", folder_path, folder_path, ())
            with patch.object(bench, "OllamaClient", lambda *args: ollama), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(AppError):
                    bench.run(missing)
        # Один вопрос и одна ловушка: поиск общий для всех вариантов и не повторяется.
        self.assertEqual(ollama.unloaded[0], bench.EMBED_MODEL)

    def test_cold_start_is_derived_from_measured_load_time(self) -> None:
        # Тёплый запрос тоже получает от Ollama несколько миллисекунд load_duration.
        rows = [question_row(1, True, cold=True, load_seconds=6.5, window=1024, prompt_chars=2430, truncated=True),
                question_row(2, True, cold=True, load_seconds=0.005, window=1024, prompt_chars=3240,
                             truncated=False)]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "w6t4_q7-q4_s42_x.json"
            bench.save(rows, None, {"key": "q7-q4"}, path)
            loaded = bench.load_rows(json.loads(path.read_text(encoding="utf-8")))
        self.assertEqual([row.cold for row in loaded], [True, False])
        # Обрезка — промпт больше окна: 900 токенов в окне 1024 влезают, 1200 — нет.
        self.assertEqual([row.truncated for row in loaded], [False, True])

    def test_list_prints_variants(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(bench.main(["list"]), 0)
        self.assertIn("q7-q8", out.getvalue())
        self.assertIn("qwen2.5:7b-instruct-q8_0", out.getvalue())


if __name__ == "__main__":
    unittest.main()
