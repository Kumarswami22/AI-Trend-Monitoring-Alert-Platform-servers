"""Send a simple test email over Gmail SMTP.

Credentials come from environment variables (GitHub Actions secrets),
never from this file.
"""
import os
import smtplib
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path


def load_dotenv(path: Path) -> None:
    """Load KEY=VALUE lines from a local .env file (used when running locally).

    Variables already set in the environment (e.g. GitHub secrets) win.
    """
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_dotenv(Path(__file__).resolve().parent.parent / ".env")

SMTP_HOST = os.environ.get("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.environ.get("SMTP_PORT", "465"))

sender = os.environ["SENDER_EMAIL"]
password = os.environ["SENDER_APP_PASSWORD"]
receiver = os.environ["RECEIVER_EMAIL"]

now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

msg = EmailMessage()
msg["Subject"] = f"Hi - test mail ({now})"
msg["From"] = sender
msg["To"] = receiver
msg.set_content(f"Hi! This is a test mail sent from GitHub Actions at {now}.")

with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT) as server:
    server.login(sender, password)
    server.send_message(msg)

print(f"Mail sent to {receiver} at {now}")
