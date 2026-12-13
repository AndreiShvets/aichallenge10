"""Замеры памяти локальной модели: того, чего нет в счётчиках ответа Ollama.

RAM меряется по процессам runner (в списке процессов — llama-server), пока идёт запрос:
поток опрашивает /proc и запоминает пик. Скорость и время до первого токена Ollama отдаёт
в счётчиках запроса, они собраны в Completion (llm.py).
"""

from __future__ import annotations

import threading
from pathlib import Path

# Чаще некуда: генерация ответа занимает секунды, пик между выборками не успевает вырасти и упасть.
SAMPLE_INTERVAL = 0.1


def process_rss_bytes(pid: int) -> int:
    """RSS процесса из /proc: сколько памяти процесс держит прямо сейчас."""
    for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    return 0


def runner_rss_bytes() -> int:
    """Сумма RSS процессов, которые исполняют веса моделей (в ps — «ollama runner»)."""
    total = 0
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes().split(b"\0")
            if not (any(arg.endswith(b"runner") or b"--model" in arg for arg in cmdline)
                    and b"ollama" in b" ".join(cmdline)):
                continue
            total += process_rss_bytes(int(entry.name))
        except OSError:
            # Процесс мог закончиться между листингом каталога и чтением его файлов.
            continue
    return total


class RamSampler:
    """Пик RSS runner за время запроса: выборки каждые SAMPLE_INTERVAL, пока сэмплер включён.

    Работает как контекст: `with RamSampler() as sampler: ...`; после — sampler.peak_gb.
    """

    def __init__(self) -> None:
        self.peak_bytes = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> RamSampler:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        # Контрольный замер: между двумя выборками поток мог не увидеть пик, а модель ещё в памяти.
        self.peak_bytes = max(self.peak_bytes, runner_rss_bytes())

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak_bytes = max(self.peak_bytes, runner_rss_bytes())
            self._stop.wait(SAMPLE_INTERVAL)

    @property
    def peak_gb(self) -> float | None:
        return round(self.peak_bytes / 2**30, 2) if self.peak_bytes else None
