"""The agent's tools, plus the SMTP send that only a human can trigger.

Rules that make these safe in production:
- Identity (user_id) and the recipient come from runtime.context, set by the
  app. The model never chooses whose memories it touches or who gets mail.
- draft_email only writes a draft into the conversation state. Sending is a
  separate function the UI calls after the user clicks "Send".
"""

import re
import smtplib
import ssl
import uuid
from dataclasses import dataclass
from email.message import EmailMessage

from langchain.messages import ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.types import Command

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


@tool
def draft_email(subject: str, body: str, runtime: ToolRuntime[Context]) -> Command | str:
    """Prepare an email draft to the recipient the user entered in the app. This does NOT send it."""
    recipient = runtime.context.recipient_email.strip()
    if not recipient:
        return "No draft was created. Ask the user to enter a recipient in the sidebar first."
    if runtime.state.get("pending_email"):
        return "A draft is already waiting for review. Ask the user to send or discard it first."
    draft = {"to": recipient, "subject": subject[:200], "body": body[:5000]}
    return Command(update={
        "pending_email": draft,
        "messages": [ToolMessage("Draft created, NOT sent. The user must review and click Send in the app.",
                                 tool_call_id=runtime.tool_call_id)],
    })


def send_email(draft: dict, sender: str, app_password: str) -> None:
    """Send a reviewed draft through Gmail SMTP. Called by the UI, never by the model."""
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
