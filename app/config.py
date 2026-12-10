"""Application configuration loaded from environment variables and ``.env``.

All settings live in a single :class:`Settings` object. Use :func:`get_settings`
to obtain the process-wide cached instance; tests can call
``get_settings.cache_clear()`` after patching the environment.
"""

from __future__ import annotations

from email.utils import getaddresses
from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class LLMProvider(StrEnum):
    """Supported LLM back-ends (all open-source model servers)."""

    OLLAMA = "ollama"


class AppMode(StrEnum):
    """Run mode.

    ``testing``: send on every run (e.g. every 30 min from CI) to
    ``TEST_RECIPIENTS`` only, always covering the last ``DEFAULT_WINDOW_DAYS``,
    with a ``[TEST]`` subject prefix. Test runs never move the production window.

    ``production``: one newsletter per ISO week to every active subscriber,
    covering everything since the last successful send.
    """

    TESTING = "testing"
    PRODUCTION = "production"


class IssuePeriod(StrEnum):
    """How often production sends an issue."""

    DAILY = "daily"  # one issue per UTC day, covering the time since the last issue
    WEEKLY = "weekly"  # one issue per ISO week (sent on Sunday)


class UnsubscribeMethod(StrEnum):
    """How readers unsubscribe."""

    MAILTO = "mailto"  # reply-style email to the sender; needs no web server
    LINK = "link"  # PUBLIC_BASE_URL/unsubscribe?email=..&token=.. (you host the endpoint)


class EmailProvider(StrEnum):
    """Supported email delivery back-ends."""

    SMTP = "smtp"
    RESEND = "resend"
    SENDGRID = "sendgrid"


class Settings(BaseSettings):
    """Typed application settings.

    Every field can be overridden with an environment variable of the same name
    (case-insensitive). A handful of fields also accept legacy aliases so that
    an existing ``.env`` keeps working.
    """

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # ------------------------------------------------------------------ app
    app_mode: AppMode = AppMode.TESTING
    test_recipients: str = Field(
        default="",
        validation_alias=AliasChoices("TEST_RECIPIENTS", "RECEIVER_EMAIL"),
        description='Comma-separated "Name <email>" or bare emails; testing mode sends only here.',
    )
    subscribers: str = Field(
        default="",
        description=(
            'Production subscriber list, comma-separated "Name <email>". When set it is the '
            "source of truth: synced into the users table on every production run."
        ),
    )
    issue_period: IssuePeriod = IssuePeriod.DAILY
    #: Newsletter name; defaults to "AI Daily" / "AI Weekly" from ISSUE_PERIOD.
    app_name: str | None = None
    environment: str = "development"
    log_level: str = "INFO"
    log_json: bool = False
    output_dir: Path = PROJECT_ROOT / "out"

    # ------------------------------------------------------------- database
    database_url: str = f"sqlite:///{(PROJECT_ROOT / 'data' / 'ai_trend_monitor.db').as_posix()}"
    db_echo: bool = False

    # ----------------------------------------------------------- run window
    default_window_days: int = Field(default=7, ge=1)
    max_window_days: int = Field(
        default=14,
        ge=1,
        description="Upper bound on the collection window when the last sent run is very old.",
    )

    # ------------------------------------------------------------------ llm
    llm_provider: LLMProvider = LLMProvider.OLLAMA
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"
    llm_temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    llm_timeout_seconds: float = 600.0
    llm_num_ctx: int = Field(default=8192, ge=2048, description="Ollama context window.")
    llm_max_retries: int = Field(default=2, ge=0, description="Re-asks on invalid JSON output.")
    qc_max_retries: int = Field(default=2, ge=0, description="Summarizer retries on QC failure.")

    # ----------------------------------------------------------- collectors
    github_token: SecretStr | None = None
    reddit_client_id: str | None = None
    reddit_client_secret: SecretStr | None = None
    http_timeout_seconds: float = 20.0
    http_user_agent: str = "ai-trend-monitor/0.1"
    items_per_section: int = Field(default=3, ge=1, le=20)
    use_embeddings: bool = True
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # ---------------------------------------------------------------- email
    email_provider: EmailProvider = EmailProvider.SMTP
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 465
    smtp_use_tls: bool = Field(default=True, description="Implicit TLS (port 465).")
    smtp_starttls: bool = Field(default=False, description="STARTTLS upgrade (port 587).")
    smtp_username: str | None = Field(
        default=None, validation_alias=AliasChoices("SMTP_USERNAME", "SENDER_EMAIL")
    )
    smtp_password: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("SMTP_PASSWORD", "SENDER_APP_PASSWORD")
    )
    email_from: str | None = Field(
        default=None, validation_alias=AliasChoices("EMAIL_FROM", "SENDER_EMAIL")
    )
    email_from_name: str | None = None  # defaults to the newsletter name
    resend_api_key: SecretStr | None = None
    sendgrid_api_key: SecretStr | None = None
    send_concurrency: int = Field(default=5, ge=1)
    send_batch_size: int = Field(default=50, ge=1)

    # ---------------------------------------------------------- unsubscribe
    public_base_url: str = "http://localhost:8000"
    unsubscribe_secret: SecretStr = SecretStr("change-me-in-production")
    unsubscribe_method: UnsubscribeMethod = UnsubscribeMethod.MAILTO

    # ------------------------------------------------------------ scheduler
    schedule_cron: str = Field(
        default="0 9 * * sun",
        description="Cron (UTC) for the local APScheduler fallback in production mode.",
    )
    test_schedule_cron: str = Field(
        default="*/30 * * * *",
        description="Cron (UTC) for the local APScheduler fallback in testing mode.",
    )

    @property
    def active_cron(self) -> str:
        """The schedule for the current mode (testing runs every 30 minutes by default)."""
        return self.test_schedule_cron if self.app_mode is AppMode.TESTING else self.schedule_cron

    @field_validator("database_url")
    @classmethod
    def _normalise_postgres_url(cls, value: str) -> str:
        """Route plain ``postgres://`` URLs (Heroku/Render style) to psycopg 3."""
        for prefix in ("postgres://", "postgresql://"):
            if value.startswith(prefix):
                return "postgresql+psycopg://" + value[len(prefix) :]
        return value

    @property
    def is_daily(self) -> bool:
        """Whether production issues are daily (else weekly)."""
        return self.issue_period is IssuePeriod.DAILY

    @property
    def newsletter_name(self) -> str:
        """Display name: ``APP_NAME``, else "AI Daily" / "AI Weekly"."""
        return self.app_name or ("AI Daily" if self.is_daily else "AI Weekly")

    @property
    def sender_name(self) -> str:
        """From-header display name."""
        return self.email_from_name or self.newsletter_name

    @property
    def period_phrase(self) -> str:
        """``today`` / ``this week`` for headings."""
        return "today" if self.is_daily else "this week"

    @property
    def production_window_days(self) -> tuple[int, int]:
        """``(first-run look-back, cap)`` in days for production windows."""
        if self.is_daily:
            return 1, 3
        return self.default_window_days, self.max_window_days

    @property
    def test_recipient_list(self) -> list[tuple[str, str]]:
        """``TEST_RECIPIENTS`` parsed into ``(name, email)`` pairs (name may be derived)."""
        return parse_addresses(self.test_recipients)

    @property
    def subscriber_list(self) -> list[tuple[str, str]]:
        """``SUBSCRIBERS`` parsed into ``(name, email)`` pairs (name may be derived)."""
        return parse_addresses(self.subscribers)

    @property
    def is_sqlite(self) -> bool:
        """Whether the configured database is SQLite."""
        return self.database_url.startswith("sqlite")


def parse_addresses(value: str) -> list[tuple[str, str]]:
    """``'Ravi <ravi@x.com>, priya@x.com'`` -> ``[("Ravi", "ravi@x.com"), ("Priya", ...)]``.

    Addresses are lower-cased, de-duplicated and entries without "@" are dropped;
    a missing name is derived from the address's local part.
    """
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    for name, address in getaddresses([value.replace(";", ",").replace("\n", ",")]):
        address = address.strip().lower()
        if "@" not in address or address in seen:
            continue
        seen.add(address)
        pairs.append((name.strip() or address.split("@")[0].title(), address))
    return pairs


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached process-wide settings instance."""
    return Settings()
