"""Отправка писем через smtplib: ежедневные сводки и предупреждения наблюдателя.

Без настроенного SMTP (тесты, заглушка, локальный запуск) письмо пишется в файл «исходящие» и в журнал:
путь письма проверяется без почтового сервера, а при первом настоящем запуске видно, что ушло.
"""

from __future__ import annotations

import smtplib
import ssl
from email.message import EmailMessage
from pathlib import Path

from config import Settings

OUTBOX_DEFAULT = Path("/tmp/w7t1_outbox.log")


class MailError(RuntimeError):
    """Письмо не ушло: проблема с SMTP-сервером или сетью."""


class Mailer:
    def __init__(self, settings: Settings, outbox: Path | None = None) -> None:
        self.settings = settings
        self.outbox = outbox or OUTBOX_DEFAULT

    @property
    def enabled(self) -> bool:
        return bool(self.settings.smtp_host and self.settings.mail_to)

    def send(self, subject: str, text: str) -> str:
        """Отправляет письмо; возвращает sent или outbox (без SMTP)."""
        message = EmailMessage()
        message["Subject"] = subject
        message["From"] = self.settings.mail_from or "Ассистент по курсу <assistant@course.local>"
        message["To"] = self.settings.mail_to or "outbox@local"
        message.set_content(text)
        if not self.enabled:
            self.outbox.parent.mkdir(parents=True, exist_ok=True)
            with open(self.outbox, "a", encoding="utf-8") as handle:
                handle.write(f"=== {subject}\n{text}\n\n")
            print(f"письмо в исходящие ({self.outbox}): {subject}", flush=True)
            return "outbox"
        try:
            if self.settings.smtp_security == "ssl":
                server = smtplib.SMTP_SSL(self.settings.smtp_host, self.settings.smtp_port, timeout=30,
                                          context=ssl.create_default_context())
            else:
                server = smtplib.SMTP(self.settings.smtp_host, self.settings.smtp_port, timeout=30)
            with server:
                if self.settings.smtp_security == "starttls":
                    server.starttls(context=ssl.create_default_context())
                if self.settings.smtp_user:
                    server.login(self.settings.smtp_user, self.settings.smtp_password)
                server.send_message(message)
        except (smtplib.SMTPException, OSError) as exc:
            raise MailError(f"письмо не отправлено: {str(exc)[:160]}") from exc
        print(f"письмо отправлено: {subject} → {self.settings.mail_to}", flush=True)
        return "sent"
