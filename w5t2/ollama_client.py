"""Клиент локальных эмбеддингов через Ollama.

Эмбеддинги делаем здесь, а не в GigaChat: на ключе эмбеддинги не оплачены
(HTTP 402), а Ollama работает на машине без ключей и без расхода токенов.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_EMBED_MODEL = "nomic-embed-text"
# Пакеты по несколько текстов: один запрос на весь корпус перегружает память сервера.
BATCH_SIZE = 16
REQUEST_TIMEOUT = 120.0


class OllamaError(RuntimeError):
    """Ollama недоступна или вернула ответ, который нельзя использовать."""


class OllamaClient:
    def __init__(self, base_url: str = DEFAULT_OLLAMA_URL, model: str = DEFAULT_EMBED_MODEL) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Возвращает по одному вектору на каждый текст, в том же порядке."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start:start + BATCH_SIZE]
            data = self._post("/api/embed", {"model": self.model, "input": batch})
            embeddings = data.get("embeddings")
            if not isinstance(embeddings, list) or len(embeddings) != len(batch):
                raise OllamaError(f"Ollama вернула {len(embeddings) if isinstance(embeddings, list) else '?'} "
                                  f"векторов на {len(batch)} текстов")
            vectors.extend(embeddings)
        return vectors

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise OllamaError(f"Ollama ответила HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise OllamaError(
                f"Нет связи с Ollama на {self.base_url}: {exc.reason}. "
                "Запустите сервер: ollama serve"
            ) from exc
