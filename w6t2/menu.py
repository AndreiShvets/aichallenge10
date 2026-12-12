"""Выбор строки из списка стрелками: сырой режим терминала, только стандартная библиотека.

Linux/macOS — termios + tty, Windows — msvcrt. Если ввод не терминал (конвейер, тесты),
меню не открывается: вызывающий код остаётся на вводе номером.
"""

from __future__ import annotations

import os
import select
import sys

WINDOW = 10
HINT = "↑↓ — выбор, Enter — подтвердить, Esc — отмена, цифры — номер"
ESCAPES = {"[A": "up", "[B": "down", "[H": "home", "[F": "end", "[1~": "home", "[4~": "end"}
WINDOWS_KEYS = {"H": "up", "P": "down", "G": "home", "O": "end", "I": "pageup", "Q": "pagedown"}


def available() -> bool:
    """Меню имеет смысл только на настоящем терминале."""
    return sys.stdin.isatty() and sys.stdout.isatty()


def choose(title: str, items: list[str], current: int | None = None,
           window: int = WINDOW) -> int | None:
    """Индекс выбранного элемента; None — отмена или меню недоступно."""
    if not items or not available():
        return None
    cursor = current if current is not None and 0 <= current < len(items) else 0
    top = max(0, min(cursor - window // 2, len(items) - window))
    saved = _enter_raw()
    typed = ""
    try:
        while True:
            _draw(title, items, cursor, top, window, typed)
            key = _read_key()
            if key == "up":
                cursor = max(0, cursor - 1)
            elif key == "down":
                cursor = min(len(items) - 1, cursor + 1)
            elif key == "home":
                cursor = 0
            elif key == "end":
                cursor = len(items) - 1
            elif key == "pageup":
                cursor = max(0, cursor - window)
            elif key == "pagedown":
                cursor = min(len(items) - 1, cursor + window)
            elif key == "enter":
                if typed:
                    return min(len(items), max(1, int(typed))) - 1
                return cursor
            elif key in ("esc", "q"):
                return None
            elif key.isdigit():
                typed += key
            elif key == "backspace":
                typed = typed[:-1]
            top = max(0, min(top, len(items) - window))
            if cursor < top:
                top = cursor
            elif cursor >= top + window:
                top = cursor - window + 1
    except KeyboardInterrupt:
        # Ctrl+C в меню — отмена выбора, а не выход из чата.
        return None
    finally:
        _leave_raw(saved)
        sys.stdout.write("\x1b[2J\x1b[H")
        sys.stdout.flush()


def _draw(title: str, items: list[str], cursor: int, top: int, window: int, typed: str) -> None:
    lines = ["\x1b[H\x1b[2J", f"{title}:\n"]
    for index in range(top, min(top + window, len(items))):
        mark = ">" if index == cursor else " "
        lines.append(f"{mark} {index + 1:>3}. {items[index]}\n")
    if len(items) > window:
        lines.append(f"  ({top + 1}–{min(top + window, len(items))} из {len(items)})\n")
    lines.append(("\nНомер: " + typed) if typed else "")
    lines.append(f"\n{HINT}\n")
    sys.stdout.write("".join(lines))
    sys.stdout.flush()


def _read_key() -> str:
    if os.name == "nt":
        return _read_key_windows()
    return _read_key_posix()


def _read_key_posix() -> str:
    char = os.read(sys.stdin.fileno(), 1).decode("utf-8", "replace")
    if char in ("\r", "\n"):
        return "enter"
    if char in ("\x7f", "\b"):
        return "backspace"
    if char == "\x1b":
        # Одиночный Esc — отмена. Продолжение читаем только если оно уже пришло:
        # блокирующее чтение двух байт повесило бы ввод на простом нажатии Esc.
        rest = ""
        while len(rest) < 4:
            ready, _, _ = select.select([sys.stdin], [], [], 0.05)
            if not ready:
                break
            rest += os.read(sys.stdin.fileno(), 1).decode("utf-8", "replace")
            if rest in ESCAPES or rest.endswith("~") or rest[-1:].isalpha():
                break
        return ESCAPES.get(rest, "esc")
    return char


def _read_key_windows() -> str:
    import msvcrt

    char = msvcrt.getwch()
    if char in ("\x00", "\xe0"):
        return WINDOWS_KEYS.get(msvcrt.getwch(), "")
    if char in ("\r", "\n"):
        return "enter"
    if char == "\x1b":
        return "esc"
    if char == "\x08":
        return "backspace"
    return char


def _enter_raw():
    """Переводит терминал в режим по одной клавише; возвращает состояние для восстановления.

    Именно setcbreak, а не setraw: setraw выключает обработку вывода, и "\n" перестаёт
    превращаться в "\r\n" — строки меню съезжают лесенкой. setcbreak оставляет вывод как есть.
    """
    if os.name == "nt":
        _enable_windows_vt()
        return None
    import termios
    import tty

    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    tty.setcbreak(fd)
    return fd, saved


def _leave_raw(saved) -> None:
    if saved is None:
        return
    import termios

    fd, state = saved
    termios.tcsetattr(fd, termios.TCSADRAIN, state)


def _enable_windows_vt() -> None:
    """Windows 10+ умеет ANSI-последовательности, но их надо разрешить явно."""
    try:
        import ctypes

        handle = ctypes.windll.kernel32.GetStdHandle(-11)
        mode = ctypes.c_uint32()
        if ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            ctypes.windll.kernel32.SetConsoleMode(handle, mode.value | 0x0004)
    except (AttributeError, OSError):
        pass
