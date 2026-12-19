"""Configuration: every knob in one validated object.

Values come from the environment. Locally that is the .env file next to this one. On
Streamlit Community Cloud the root-level keys of the app's Secrets box are
exported as environment variables, so the same code reads both.

Validation runs once, at startup. A typo or a missing key fails the deploy
with a clear message instead of failing the first user.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_ENV_FILE = Path(__file__).with_name(".env")
# Provider SDKs (OpenAI, LangSmith) read their keys straight from os.environ,
# so the file is exported there too. Variables that are already set win.
load_dotenv(_ENV_FILE, override=False)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=_ENV_FILE if _ENV_FILE.exists() else None, extra="ignore")

    # dev: free-text user name, console logs. prod: Google login, JSON logs, strict checks.
    app_env: Literal["dev", "prod"] = Field(default="dev", validation_alias="APP_ENV")

    # --- models ------------------------------------------------------------
    model: str = Field(validation_alias="MODEL", min_length=1)                  # e.g. openai:gpt-5.4-mini
    fallback_model: str | None = Field(default=None, validation_alias="FALLBACK_MODEL")
    embeddings_model: str = Field(default="text-embedding-3-small", validation_alias="EMBEDDINGS")
    openai_api_key: SecretStr | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    model_timeout_s: float = 30.0
    model_max_retries: int = 2

    # --- database (Neon / Supabase / local Postgres with pgvector) ----------
    db_uri: SecretStr | None = Field(default=None, validation_alias="DB_URI")

    # --- access and cost control -------------------------------------------
    # Comma-separated emails. Empty = any Google account can sign in.
    allowed_emails: str = Field(default="", validation_alias="ALLOWED_EMAILS")
    max_messages_per_day: int = Field(default=50, validation_alias="MAX_MESSAGES_PER_DAY")
    max_message_chars: int = 4000
    # Whole-app spend cap per day in USD; chat pauses for everyone once reached. 0 = no cap.
    max_daily_cost_usd: float = Field(default=5.0, validation_alias="MAX_DAILY_COST_USD")
    # Comma-separated emails that see app-wide cost totals. In dev everyone does.
    admin_emails: str = Field(default="", validation_alias="ADMIN_EMAILS")

    # --- semantic answer cache (Redis 8 / Redis Stack; see semantic_cache.py) ---
    redis_url: SecretStr | None = Field(default=None, validation_alias="REDIS_URL")    # unset = no cache
    # Cosine distance (0-2). Lower = stricter. Measured values are in semantic_cache.py.
    semantic_cache_distance: float = Field(default=0.15, ge=0, le=2, validation_alias="SEMANTIC_CACHE_DISTANCE")
    semantic_cache_ttl_s: int = Field(default=86_400, gt=0, validation_alias="SEMANTIC_CACHE_TTL_S")

    # --- email -------------------------------------------------------------
    gmail_address: str = Field(default="", validation_alias="GMAIL_ADDRESS")
    gmail_app_password: SecretStr = Field(default=SecretStr(""), validation_alias="GMAIL_APP_PASSWORD")

    # --- observability -----------------------------------------------------
    langsmith_tracing: bool = Field(default=False, validation_alias="LANGSMITH_TRACING")
    langsmith_api_key: SecretStr | None = Field(default=None, validation_alias="LANGSMITH_API_KEY")
    langsmith_project: str = Field(default="maya-chatbot", validation_alias="LANGSMITH_PROJECT")

    @property
    def allowed(self) -> set[str]:
        return {e.strip().lower() for e in self.allowed_emails.split(",") if e.strip()}

    @property
    def admins(self) -> set[str]:
        return {e.strip().lower() for e in self.admin_emails.split(",") if e.strip()}

    @property
    def email_enabled(self) -> bool:
        return bool(self.gmail_address and self.gmail_app_password.get_secret_value())

    @property
    def is_prod(self) -> bool:
        return self.app_env == "prod"

    @model_validator(mode="after")
    def _rules(self) -> "Settings":
        if self.model.startswith("openai:") and not self.openai_api_key:
            raise ValueError("MODEL uses OpenAI but OPENAI_API_KEY is not set")
        if self.redis_url and not self.openai_api_key:
            raise ValueError("REDIS_URL enables the semantic cache, which needs OPENAI_API_KEY for embeddings")
        if self.is_prod:
            problems = []
            if not self.db_uri:
                problems.append("DB_URI is required (memories and chats must survive a restart)")
            if not (self.langsmith_tracing and self.langsmith_api_key):
                problems.append("LANGSMITH_TRACING=true and LANGSMITH_API_KEY are required (no blind production)")
            if problems:
                raise ValueError("refusing to start with APP_ENV=prod: " + "; ".join(problems))
        return self


@lru_cache
def get_settings() -> Settings:
    """Built once per process, on first use (never at import time, so tests stay offline)."""
    return Settings()
