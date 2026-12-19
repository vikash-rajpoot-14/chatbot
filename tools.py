"""The agent's tools, plus the SMTP function behind send_email.

Rules that make these safe in production:
- Identity (user_id) and the recipient come from runtime.context, set by the
  app. The model never chooses whose memories it touches or who gets mail.
- send_email is paused by HumanInTheLoopMiddleware (see agent.py) before it
  runs. It only executes after the user approves (or edits) it in the app.
- SMTP credentials live in the `mailer` closure, never in state or context,
  so they never reach the model or a trace.
"""

import re
import smtplib
import ssl
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from email.message import EmailMessage

from langchain.tools import ToolRuntime, tool

SECRET_PATTERN = re.compile(r"password|passcode|\bpin\b|cvv|api[ _-]?key|secret|card number", re.I)


@dataclass
class Context:
    user_id: str
    recipient_email: str = ""


@tool
def remember(fact: str, runtime: ToolRuntime[Context]) -> str:
    """Save a useful, lasting fact the user shared about themselves."""
    if SECRET_PATTERN.search(fact):
        return "Not saved: secrets, passwords and payment details are never stored."
    namespace = ("memories", runtime.context.user_id)
    runtime.store.put(namespace, str(uuid.uuid4()), {"fact": fact[:300]})
    return "Saved that for future conversations."


Mailer = Callable[[dict], None]


def make_send_email(mailer: Mailer):
    """Build the send_email tool around a mailer (real SMTP in the app, a fake in tests)."""

    @tool
    def send_email(subject: str, body: str, runtime: ToolRuntime[Context]) -> str:
        """Send an email to the recipient the user entered in the app.

        The user is asked to approve, edit or cancel it before it is sent.
        """
        recipient = runtime.context.recipient_email.strip()
        if not recipient:
            return "Not sent: no recipient. Ask the user to enter one in the sidebar first."
        try:
            mailer({"to": recipient, "subject": subject[:200], "body": body[:5000]})
        except (OSError, RuntimeError, smtplib.SMTPException) as error:
            return f"Not sent: the mail server failed ({type(error).__name__}). Tell the user to try again later."
        return "Email sent. The user approved it."

    return send_email


def smtp_send(draft: dict, sender: str, app_password: str) -> None:
    """Send an approved email through Gmail SMTP."""
    if not sender or not app_password:
        raise RuntimeError("Email is not configured (GMAIL_ADDRESS / GMAIL_APP_PASSWORD).")
    message = EmailMessage()
    message["From"] = sender
    message["To"] = draft["to"]
    message["Subject"] = draft["subject"]
    message.set_content(draft["body"])
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=ssl.create_default_context(), timeout=20) as smtp:
        smtp.login(sender, app_password.replace(" ", ""))
        smtp.send_message(message)
