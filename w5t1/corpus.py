"""Загрузка корпуса: Markdown-документы репозитория и Python-код одного проекта.

Корпус собирается из файлов, а не из списка в коде: новый README попадает в индекс
сам. Пути хранятся относительно корня репозитория, чтобы в метаданных был
читаемый source, а не абсолютный путь машины.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
REPO_ROOT = PROJECT_DIR.parent
# Код берём из одного проекта: его файлы связаны между собой (сервер и клиент MCP).
CODE_PROJECT = "w4t5"
SKIPPED_DIRS = {".cache", "__pycache__", "certs", "workspace", ".git"}


@dataclass(frozen=True)
class Document:
    """Один файл корпуса с полным текстом."""

    source: str
    kind: str  # "markdown" или "python"
    text: str


def load_corpus(repo_root: Path = REPO_ROOT) -> list[Document]:
    documents = [_read(path, repo_root, "markdown") for path in _markdown_files(repo_root)]
    documents.extend(_read(path, repo_root, "python") for path in _python_files(repo_root / CODE_PROJECT))
    return documents


def _markdown_files(repo_root: Path) -> list[Path]:
    """README и AGENTS.md корня и каждого проекта, без служебных папок."""
    found = [repo_root / "README.md", repo_root / "AGENTS.md"]
    found.extend(sorted(repo_root.glob("w*/README.md")))
    return [path for path in found if path.is_file()]


def _python_files(project_dir: Path) -> list[Path]:
    return sorted(
        path for path in project_dir.rglob("*.py")
        if not SKIPPED_DIRS.intersection(path.parts)
    )


def _read(path: Path, repo_root: Path, kind: str) -> Document:
    return Document(
        source=path.relative_to(repo_root).as_posix(),
        kind=kind,
        text=path.read_text(encoding="utf-8"),
    )
