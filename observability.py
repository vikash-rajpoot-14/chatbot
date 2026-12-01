"""Logs, traces and user feedback.

- Logs: structlog, JSON lines in prod (Streamlit Cloud shows them under
  "Manage app"), readable console output in dev.
- Traces: LangSmith. Turned on purely by environment (LANGSMITH_TRACING,
  LANGSMITH_API_KEY, LANGSMITH_PROJECT). Every chat turn is one trace with
  the user, thread and environment attached as metadata.
- Feedback: the thumbs under each answer are written to LangSmith on that
  turn's trace, so bad answers can be filtered and turned into eval cases.
"""

import logging
import sys
from functools import lru_cache

import structlog
from langsmith import Client


def configure_logging(json_logs: bool, level: str = "INFO") -> None:
    processors = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
    ]
    if json_logs:
        processors += [structlog.processors.format_exc_info, structlog.processors.JSONRenderer()]
    else:
        processors.append(structlog.dev.ConsoleRenderer())
    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelName(level)),
        logger_factory=structlog.PrintLoggerFactory(sys.stdout),
        cache_logger_on_first_use=True,
    )
    for noisy in ("httpx", "httpcore", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


log = structlog.get_logger("maya")


@lru_cache
def _langsmith() -> Client:
    return Client()


def record_feedback(run_id: str, score: int, enabled: bool) -> None:
    """Attach a thumbs up (1) or down (0) to a chat turn's trace. Never breaks the UI."""
    if not enabled:
        return
    try:
        _langsmith().create_feedback(run_id, key="user_thumbs", score=score)
        log.info("feedback.saved", run_id=run_id, score=score)
    except Exception as error:   # feedback is best effort; the chat must keep working
        log.warning("feedback.failed", run_id=run_id, error=str(error))
