"""Замеры локальной LLM в Ollama: запросы разной сложности, ресурсы, холодный и тёплый запуск, граница контекста.

Запуск:
  python3 main.py --models llama3.2:3b,qwen2.5:7b --stage all
  python3 main.py --models qwen2.5:32b --stage контекст --ctx 2048,4096,8192
  python3 main.py --models qwen2.5:32b --stage память
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from ollama_client import Generation, OllamaClient, OllamaError, process_rss_bytes, runner_pids

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"
DEFAULT_MODELS = ["llama3.2:3b", "qwen2.5:7b", "qwen2.5-coder:14b"]
# Порог из задания: падение скорости вдвое относительно базовой; таймаут — верхняя граница ожидания.
SLOWDOWN_FACTOR = 2.0
# База скорости — только по ответам не короче этого: на 3-токенном ответе tok/s не отражает генерацию.
BASELINE_MIN_TOKENS = 50
REQUEST_TIMEOUT_MINUTES = 5.0

QUERIES = {
    "простой": "Сколько будет 17 умножить на 23? Ответь только числом.",
    "средний": "Объясни разницу между TCP и UDP в пяти коротких пунктах.",
    "сложный": (
        "Есть массив целых чисел. Нужно найти длину самой длинной возрастающей подпоследовательности "
        "за O(n log n). Объясни идею алгоритма и покажи реализацию на Python с короткими пояснениями."
    ),
}

# Длинный промпт для замера скорости на длинном вводе: повтор одного абзаца без смысла, чтобы не влиять на ответ.
LONG_FILLER = "Ниже текст для проверки длинного контекста. Не отвечай на него подробно. "


def build_long_prompt(repeats: int) -> str:
    body = " ".join([LONG_FILLER] * repeats)
    return f"{body}\nВ одном слове: сколько раз в тексте выше встретилось слово «контекст»?"


@dataclass
class Row:
    stage: str
    model: str
    label: str
    num_ctx: int | None
    file_gb: float
    prompt_tokens: int
    output_tokens: int
    tokens_per_s: float
    load_s: float
    prompt_eval_s: float
    eval_s: float
    wall_s: float
    ram_gb: float | None
    done_reason: str
    answer: str
    error: str = ""
    ps_gb: float | None = None


def loaded_gb(client: OllamaClient, model: str) -> float | None:
    """Размер модели, который Ollama держит в памяти (/api/ps): второй способ замера RAM."""
    for item in client.loaded():
        if item.get("name") == model:
            return round(int(item.get("size") or 0) / 2**30, 2)
    return None


def process_ram_gb() -> float | None:
    """RSS процессов runner: сколько памяти реально занято весами и буферами модели во время генерации."""
    pids = runner_pids()
    if not pids:
        return None
    return round(sum(process_rss_bytes(pid) for pid in pids) / 2**30, 2)


def make_row(stage: str, model: str, label: str, num_ctx: int | None, file_gb: float,
             gen: Generation, ram_gb: float | None, answer_limit: int = 300) -> Row:
    return Row(
        stage=stage, model=model, label=label, num_ctx=num_ctx, file_gb=round(file_gb, 2),
        prompt_tokens=gen.prompt_tokens, output_tokens=gen.output_tokens,
        tokens_per_s=round(gen.tokens_per_s, 2), load_s=round(gen.load_s, 2),
        prompt_eval_s=round(gen.prompt_eval_s, 2), eval_s=round(gen.eval_s, 2),
        wall_s=round(gen.wall_s, 2), ram_gb=ram_gb, done_reason=gen.done_reason,
        answer=gen.text[:answer_limit],
    )


def error_row(stage: str, model: str, label: str, num_ctx: int | None, file_gb: float, message: str) -> Row:
    return Row(stage=stage, model=model, label=label, num_ctx=num_ctx, file_gb=round(file_gb, 2),
               prompt_tokens=0, output_tokens=0, tokens_per_s=0.0, load_s=0.0, prompt_eval_s=0.0,
               eval_s=0.0, wall_s=0.0, ram_gb=None, done_reason="error", answer="", error=message)


def generation_baseline(rows: list[Row], model: str) -> float:
    """Медиана скорости генерации по ответам достаточной длины: на коротком ответе tok/s шумный и завышенный."""
    speeds = sorted(r.tokens_per_s for r in rows
                    if r.model == model and r.stage == "запросы" and r.output_tokens >= BASELINE_MIN_TOKENS)
    if not speeds:
        return 0.0
    return speeds[len(speeds) // 2]


def stage_queries(client: OllamaClient, model: str, file_gb: float, rows: list[Row]) -> None:
    """Три запроса разной сложности: ответы, скорость и время на каждом."""
    for label, prompt in QUERIES.items():
        gen = client.generate(model, prompt, num_predict=800)
        rows.append(make_row("запросы", model, label, None, file_gb, gen, process_ram_gb()))
        print(f"  {label:8} {gen.output_tokens:4} ток  {gen.tokens_per_s:5.1f} ток/с  {gen.wall_s:6.1f} с")


def stage_memory(client: OllamaClient, model: str, file_gb: float, rows: list[Row]) -> None:
    """RAM двумя способами после ответа: /api/ps (что держит Ollama) и RSS runner (что занято в ОС)."""
    gen = client.generate(model, QUERIES["простой"], num_predict=40)
    row = make_row("память", model, "после ответа", None, file_gb, gen, process_ram_gb())
    row.ps_gb = loaded_gb(client, model)
    rows.append(row)
    print(f"  /api/ps {row.ps_gb} ГБ   RSS runner {row.ram_gb} ГБ")


def stage_cold_warm(client: OllamaClient, model: str, file_gb: float, rows: list[Row]) -> None:
    """Холодный запуск: модель выгружена, первый запрос грузит веса. Тёплый: тот же запрос без загрузки."""
    client.unload(model)
    cold = client.generate(model, QUERIES["простой"], num_predict=40)
    rows.append(make_row("холодный", model, "первый запуск", None, file_gb, cold, process_ram_gb()))
    warm = client.generate(model, QUERIES["простой"], num_predict=40)
    rows.append(make_row("тёплый", model, "повторный", None, file_gb, warm, process_ram_gb()))
    print(f"  холодный: загрузка {cold.load_s:.1f} с, всего {cold.wall_s:.1f} с")
    print(f"  тёплый:   загрузка {warm.load_s:.1f} с, всего {warm.wall_s:.1f} с")


def stage_prompt_length(client: OllamaClient, model: str, file_gb: float, rows: list[Row]) -> None:
    """Короткий и длинный ввод: как время ответа зависит от длины промпта."""
    for label, repeats in (("короткий ввод", 1), ("длинный ввод", 150)):
        gen = client.generate(model, build_long_prompt(repeats), num_predict=60)
        rows.append(make_row("длина промпта", model, label, None, file_gb, gen, process_ram_gb()))
        print(f"  {label:14} промпт {gen.prompt_tokens:5} ток  обработка {gen.prompt_eval_s:6.1f} с  "
              f"генерация {gen.tokens_per_s:5.1f} ток/с")


def stage_context(client: OllamaClient, model: str, file_gb: float, rows: list[Row],
                  contexts: list[int], baseline_tps: float) -> None:
    """Граница контекста: растим num_ctx, пока скорость не упадёт вдвое или запрос не уложится в таймаут."""
    limit_s = REQUEST_TIMEOUT_MINUTES * 60
    for num_ctx in contexts:
        repeats = max(1, num_ctx // 40)
        prompt = build_long_prompt(repeats)
        try:
            started = time.perf_counter()
            gen = client.generate(model, prompt, num_ctx=num_ctx, num_predict=40)
            elapsed = time.perf_counter() - started
        except OllamaError as exc:
            rows.append(error_row("контекст", model, f"num_ctx={num_ctx}", num_ctx, file_gb, str(exc)))
            print(f"  num_ctx={num_ctx}: ошибка — {str(exc)[:120]}")
            break
        rows.append(make_row("контекст", model, f"num_ctx={num_ctx}", num_ctx, file_gb, gen, process_ram_gb()))
        slow = baseline_tps > 0 and gen.tokens_per_s < baseline_tps / SLOWDOWN_FACTOR
        print(f"  num_ctx={num_ctx:6} промпт {gen.prompt_tokens:6} ток  {gen.tokens_per_s:5.1f} ток/с  "
              f"обработка {gen.prompt_eval_s:6.1f} с  всего {elapsed:6.1f} с")
        if slow or elapsed > limit_s:
            print("  граница: скорость упала вдвое или время вышло за 5 минут")
            break


def measure_model(client: OllamaClient, model: str, stages: set[str], contexts: list[int],
                  rows: list[Row]) -> None:
    file_gb = client.model_file_bytes(model) / 2**30
    print(f"\n== {model}: файл {file_gb:.2f} ГБ")
    baseline = 0.0
    if "запросы" in stages:
        print("запросы:")
        stage_queries(client, model, file_gb, rows)
        baseline = generation_baseline(rows, model)
    if "холодный" in stages:
        print("запуск:")
        stage_cold_warm(client, model, file_gb, rows)
    if "память" in stages:
        print("память:")
        stage_memory(client, model, file_gb, rows)
    if "длина" in stages:
        print("длина промпта:")
        stage_prompt_length(client, model, file_gb, rows)
    if "контекст" in stages:
        print("граница контекста:")
        stage_context(client, model, file_gb, rows, contexts, baseline)
    client.unload(model)


def print_table(headers: list[str], rows: list[list[str]]) -> None:
    widths = [max(len(str(v)) for v in column) for column in zip(headers, *rows)]
    print("  ".join(h.ljust(w) for h, w in zip(headers, widths)))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print("  ".join(str(v).ljust(w) for v, w in zip(row, widths)))


def parse_args(argv: list[str]) -> dict[str, Any]:
    options: dict[str, Any] = {"models": DEFAULT_MODELS, "stages": "all", "ctx": [2048, 4096, 8192, 16384, 32768]}
    index = 0
    while index < len(argv):
        name, sep, value = argv[index].partition("=")
        if name not in ("--models", "--stage", "--ctx"):
            raise SystemExit(f"Неизвестный аргумент {name}. Доступны: --models, --stage, --ctx.")
        if not sep:
            index += 1
            if index >= len(argv):
                raise SystemExit(f"Аргумент {name} без значения.")
            value = argv[index]
        if name == "--models":
            options["models"] = [m.strip() for m in value.split(",") if m.strip()]
        elif name == "--stage":
            options["stages"] = value
        else:
            options["ctx"] = [int(v) for v in value.split(",") if v.strip()]
        index += 1
    return options


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    options = parse_args(sys.argv[1:] if argv is None else argv)
    stages = {"запросы", "холодный", "память", "длина", "контекст"} if options["stages"] == "all" else set(options["stages"].split(","))
    client = OllamaClient()
    rows: list[Row] = []
    try:
        for model in options["models"]:
            measure_model(client, model, stages, options["ctx"], rows)
    except OllamaError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    path = RESULTS_DIR / f"w6t1_{stamp}.json"
    path.write_text(json.dumps([asdict(r) for r in rows], ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nРезультаты: {path.relative_to(PROJECT_DIR)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
