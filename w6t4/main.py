"""Точка входа w6t4: стенд оптимизации локальной модели. Сценарий и аргументы — в bench.py."""

from __future__ import annotations

import sys

import bench


def main() -> int:
    return bench.main(sys.argv[1:])


if __name__ == "__main__":
    sys.exit(main())
