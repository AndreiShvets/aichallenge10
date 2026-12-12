"""Клиент генерации Ollama с таймингами сервера и замером памяти процесса.

Длительности Ollama отдаёт в наносекундах: load_duration — загрузка весов в память,
eval_duration — генерация ответа. По ним считаем tok/s и время загрузки без шума от сети.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
# Длинный запрос на CPU может идти минутами: таймаут выше, чем у RAG-клиентов.
REQUEST_TIMEOUT = 900.0
NS_PER_S = 1e9


class OllamaError(RuntimeError):
    """Ollama недоступна или вернула ответ, который нельзя использовать."""


@dataclass(frozen=True)
class Generation:
    text: str
    prompt_tokens: int
    output_tokens: int
    load_s: float
    prompt_eval_s: float
    eval_s: float
    wall_s: float
    done_reason: str

    @property
    def tokens_per_s(self) -> float:
        return self.output_tokens / self.eval_s if self.eval_s > 0 else 0.0


class OllamaClient:
    def __init__(self, base_url: str = DEFAULT_OLLAMA_URL) -> None:
        self.base_url = base_url.rstrip("/")

    def generate(self, model: str, prompt: str, num_ctx: int | None = None, num_predict: int = 800) -> Generation:
        """Один запрос к /api/chat без потока. Температура 0 и фиксированный seed — для повторяемости."""
        options: dict[str, Any] = {"temperature": 0, "seed": 42, "num_predict": num_predict}
        if num_ctx is not None:
            options["num_ctx"] = num_ctx
        started = time.perf_counter()
        data = self._post(
            "/api/chat",
            {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False, "options": options},
        )
        wall = time.perf_counter() - started
        return Generation(
            text=str(data.get("message", {}).get("content", "")).strip(),
            prompt_tokens=int(data.get("prompt_eval_count") or 0),
            output_tokens=int(data.get("eval_count") or 0),
            load_s=float(data.get("load_duration") or 0) / NS_PER_S,
            prompt_eval_s=float(data.get("prompt_eval_duration") or 0) / NS_PER_S,
            eval_s=float(data.get("eval_duration") or 0) / NS_PER_S,
            wall_s=wall,
            done_reason=str(data.get("done_reason") or ""),
        )

    def unload(self, model: str) -> None:
        """keep_alive=0 выгружает модель из памяти: следующий запуск будет холодным."""
        self._post("/api/generate", {"model": model, "keep_alive": 0})

    def loaded(self) -> list[dict[str, Any]]:
        """Загруженные модели с размером в памяти по данным сервера (/api/ps)."""
        return self._get("/api/ps").get("models", [])

    def model_file_bytes(self, model: str) -> int:
        """Размер файла модели на диске по данным сервера (/api/show не даёт его, берём /api/tags)."""
        for item in self._get("/api/tags").get("models", []):
            if item.get("name") == model or item.get("model") == model:
                return int(item.get("size") or 0)
        raise OllamaError(f"Модель {model} не найдена в Ollama. Скачайте: ollama pull {model}")

    def _get(self, path: str) -> dict[str, Any]:
        return self._request(urllib.request.Request(f"{self.base_url}{path}", method="GET"))

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        return self._request(request)

    def _request(self, request: urllib.request.Request) -> dict[str, Any]:
        try:
            with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise OllamaError(f"Ollama ответила HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise OllamaError(
                f"Нет связи с Ollama на {self.base_url}: {exc.reason}. Запустите сервер: ollama serve"
            ) from exc


def process_rss_bytes(pid: int) -> int:
    """RSS процесса из /proc: сколько памяти реально занято процессом во время генерации."""
    status = Path(f"/proc/{pid}/status")
    for line in status.read_text(encoding="utf-8").splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    raise OllamaError(f"В /proc/{pid}/status нет VmRSS")


def runner_pids() -> list[int]:
    """Процессы, которые выполняют веса модели: ollama runner (в списке ps они видны как 'ollama runner')."""
    pids: list[int] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if any(arg.endswith(b"runner") or b"--model" in arg for arg in cmdline) and b"ollama" in b" ".join(cmdline):
            pids.append(int(entry.name))
    return pids
