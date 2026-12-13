"""Отмена запроса к модели из другого потока: закрытие сокета прерывает чтение.

Общий для всех провайдеров. Закрытый сокет — единственный способ остановить генерацию,
которую сервер уже начал: он перестаёт слать и, у Ollama, перестаёт считать.
"""

from __future__ import annotations

import http.client
import socket
import threading


class Cancelled(Exception):
    """Запрос отменён пользователем; это не ошибка и не выводится как сбой."""


class CancelToken:
    """Держит сокет запроса. Сокет запоминается сам: после getresponse http.client отдаёт его ответу
    и обнуляет conn.sock, поэтому искать его через соединение в момент отмены нельзя.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._socket: socket.socket | None = None
        self._cancelled = False

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def attach(self, conn: http.client.HTTPConnection) -> bool:
        """Вызывать после request(): сокет уже открыт. False — отмена уже была, запрос не читаем."""
        with self._lock:
            if self._cancelled:
                return False
            self._socket = conn.sock
            return True

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            sock = self._socket
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
