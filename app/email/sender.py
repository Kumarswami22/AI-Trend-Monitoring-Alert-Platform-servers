"""Email delivery behind one interface: SMTP (default), Resend or SendGrid.

Senders are async context managers so SMTP can reuse one authenticated
connection for a whole batch::

    async with build_sender(settings) as sender:
        await sender.send(message)

:class:`SendError` distinguishes *permanent* failures (bad address: don't
retry, don't block the run) from *transient* ones (retry on the next run).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from email.message import EmailMessage
from email.utils import formataddr, make_msgid
from types import TracebackType
from typing import Any

import aiosmtplib
import httpx
import structlog

from app.config import EmailProvider, Settings

log = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True)
class OutgoingEmail:
    """One message to one recipient."""

    to_email: str
    to_name: str
    subject: str
    html: str
    text: str
    headers: dict[str, str] = field(default_factory=dict)


class SendError(Exception):
    """Delivery failed. ``permanent`` failures should not be retried."""

    def __init__(self, message: str, *, permanent: bool = False) -> None:
        super().__init__(message)
        self.permanent = permanent


class EmailSender(ABC):
    """Base class for delivery providers."""

    def __init__(self, from_email: str, from_name: str) -> None:
        self.from_email = from_email
        self.from_name = from_name

    async def __aenter__(self) -> EmailSender:
        await self.open()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    async def open(self) -> None:  # noqa: B027 - optional hook
        """Prepare connections (optional)."""

    async def close(self) -> None:  # noqa: B027 - optional hook
        """Release connections (optional)."""

    @abstractmethod
    async def send(self, message: OutgoingEmail) -> None:
        """Deliver one message.

        Raises:
            SendError: On failure.
        """

    def to_mime(self, message: OutgoingEmail) -> EmailMessage:
        """Build a multipart/alternative MIME message (text + HTML)."""
        mime = EmailMessage()
        mime["Subject"] = message.subject
        mime["From"] = formataddr((self.from_name, self.from_email))
        mime["To"] = formataddr((message.to_name, message.to_email))
        mime["Message-ID"] = make_msgid(domain=self.from_email.split("@")[-1])
        for key, value in message.headers.items():
            mime[key] = value
        mime.set_content(message.text)
        mime.add_alternative(message.html, subtype="html")
        return mime


class SmtpSender(EmailSender):
    """SMTP via aiosmtplib (Gmail: port 465 + app password)."""

    def __init__(
        self,
        *,
        host: str,
        port: int,
        username: str | None,
        password: str | None,
        use_tls: bool,
        start_tls: bool,
        from_email: str,
        from_name: str,
        timeout: float = 30.0,
    ) -> None:
        super().__init__(from_email, from_name)
        self._params: dict[str, Any] = {
            "hostname": host,
            "port": port,
            "use_tls": use_tls,
            "start_tls": start_tls,
            "timeout": timeout,
        }
        self._username = username
        self._password = password
        self._smtp: aiosmtplib.SMTP | None = None

    async def open(self) -> None:
        self._smtp = aiosmtplib.SMTP(**self._params)
        try:
            await self._smtp.connect()
            if self._username and self._password:
                await self._smtp.login(self._username, self._password)
        except aiosmtplib.SMTPAuthenticationError as exc:
            raise SendError(f"SMTP login failed: {exc}", permanent=False) from exc
        except (aiosmtplib.SMTPException, OSError) as exc:
            raise SendError(f"SMTP connection failed: {exc}") from exc

    async def close(self) -> None:
        if self._smtp is not None and self._smtp.is_connected:
            try:
                await self._smtp.quit()
            except aiosmtplib.SMTPException:
                self._smtp.close()
        self._smtp = None

    async def send(self, message: OutgoingEmail) -> None:
        for attempt in (1, 2):
            if self._smtp is None or not self._smtp.is_connected:
                await self.open()
            assert self._smtp is not None
            try:
                await self._smtp.send_message(self.to_mime(message))
                return
            except aiosmtplib.SMTPServerDisconnected as exc:
                if attempt == 2:
                    raise SendError(f"SMTP disconnected: {exc}") from exc
                self._smtp = None  # reconnect once
            except aiosmtplib.SMTPRecipientsRefused as exc:
                raise SendError(f"Recipient refused: {exc}", permanent=True) from exc
            except aiosmtplib.SMTPResponseException as exc:
                raise SendError(
                    f"SMTP {exc.code}: {exc.message}", permanent=500 <= exc.code < 600
                ) from exc
            except (aiosmtplib.SMTPException, OSError) as exc:
                raise SendError(f"SMTP error: {exc}") from exc


class _HttpApiSender(EmailSender):
    """Shared logic for JSON email APIs."""

    url: str

    def __init__(self, api_key: str, from_email: str, from_name: str) -> None:
        super().__init__(from_email, from_name)
        self._api_key = api_key
        self._client: httpx.AsyncClient | None = None

    async def open(self) -> None:
        self._client = httpx.AsyncClient(
            timeout=30.0, headers={"Authorization": f"Bearer {self._api_key}"}
        )

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    @abstractmethod
    def payload(self, message: OutgoingEmail) -> dict[str, Any]:
        """Provider-specific JSON body."""

    async def send(self, message: OutgoingEmail) -> None:
        if self._client is None:
            await self.open()
        assert self._client is not None
        try:
            response = await self._client.post(self.url, json=self.payload(message))
        except httpx.HTTPError as exc:
            raise SendError(f"{type(self).__name__}: {exc}") from exc
        if response.is_error:
            permanent = 400 <= response.status_code < 500 and response.status_code != 429
            raise SendError(
                f"{type(self).__name__} HTTP {response.status_code}: {response.text[:300]}",
                permanent=permanent,
            )


class ResendSender(_HttpApiSender):
    """https://resend.com email API."""

    url = "https://api.resend.com/emails"

    def payload(self, message: OutgoingEmail) -> dict[str, Any]:
        return {
            "from": formataddr((self.from_name, self.from_email)),
            "to": [message.to_email],
            "subject": message.subject,
            "html": message.html,
            "text": message.text,
            "headers": message.headers,
        }


class SendGridSender(_HttpApiSender):
    """SendGrid v3 mail-send API."""

    url = "https://api.sendgrid.com/v3/mail/send"

    def payload(self, message: OutgoingEmail) -> dict[str, Any]:
        return {
            "personalizations": [{"to": [{"email": message.to_email, "name": message.to_name}]}],
            "from": {"email": self.from_email, "name": self.from_name},
            "subject": message.subject,
            "content": [
                {"type": "text/plain", "value": message.text},
                {"type": "text/html", "value": message.html},
            ],
            "headers": message.headers,
        }


def build_sender(settings: Settings) -> EmailSender:
    """Instantiate the configured provider.

    Raises:
        SendError: If required credentials are missing.
    """
    from_email = settings.email_from or settings.smtp_username
    if not from_email:
        raise SendError(
            "EMAIL_FROM (or SMTP_USERNAME/SENDER_EMAIL) is not configured", permanent=True
        )
    if settings.email_provider is EmailProvider.RESEND:
        if not settings.resend_api_key:
            raise SendError("RESEND_API_KEY is not set", permanent=True)
        return ResendSender(
            settings.resend_api_key.get_secret_value(), from_email, settings.sender_name
        )
    if settings.email_provider is EmailProvider.SENDGRID:
        if not settings.sendgrid_api_key:
            raise SendError("SENDGRID_API_KEY is not set", permanent=True)
        return SendGridSender(
            settings.sendgrid_api_key.get_secret_value(), from_email, settings.sender_name
        )
    if not settings.smtp_username or not settings.smtp_password:
        raise SendError("SMTP_USERNAME / SMTP_PASSWORD are not configured", permanent=True)
    return SmtpSender(
        host=settings.smtp_host,
        port=settings.smtp_port,
        username=settings.smtp_username,
        password=settings.smtp_password.get_secret_value(),
        use_tls=settings.smtp_use_tls,
        start_tls=settings.smtp_starttls,
        from_email=from_email,
        from_name=settings.sender_name,
    )
