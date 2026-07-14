import json
import sys
import logging
from pathlib import Path

import requests

# --------------------------------------------------
# Logging
# --------------------------------------------------
LOG_PATH = Path(__file__).resolve().parent / "hook.log"

logging.basicConfig(
    filename=str(LOG_PATH),
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logging.info("========== NEW HOOK EXECUTION ==========")

PII_URL = "http://localhost:8000/v1/pii/detect"


def read_stdin():
    """Read JSON from Cursor."""
    raw = sys.stdin.buffer.read()

    logging.info(f"Raw bytes: {raw[:30]!r}")

    try:
        text = raw.decode("utf-8-sig")
    except Exception:
        text = raw.decode("utf-8", errors="replace")

    text = text.strip()

    logging.info(f"Decoded input: {text}")

    return text


def apply_redaction(text, entities):
    """
    Replace detected entities with placeholders.
    """

    if not entities:
        return text

    redacted = text

    for entity in sorted(entities, key=lambda e: e["start"], reverse=True):

        start = entity["start"]
        end = entity["end"]

        # Use [] instead of <> because Cursor strips HTML-like tags
        placeholder = f"[{entity['type'].upper()}]"

        redacted = (
            redacted[:start]
            + placeholder
            + redacted[end:]
        )

    return redacted


def redact_prompt(prompt):
    logging.info(f"Calling {PII_URL}")

    response = requests.post(
        PII_URL,
        json={"text": prompt},
        timeout=30
    )

    response.raise_for_status()

    result = response.json()

    logging.info(f"PII Response: {result}")

    entities = result.get("entities", [])

    redacted_prompt = apply_redaction(prompt, entities)

    logging.info(f"Original Prompt : {prompt}")
    logging.info(f"Redacted Prompt: {redacted_prompt}")

    return redacted_prompt, entities


def main():
    raw = ""

    try:
        raw = read_stdin()
        payload = json.loads(raw)

        logging.info(f"Parsed payload: {payload}")

        prompt = ""

        if "prompt" in payload:
            prompt = payload["prompt"]

        elif "messages" in payload:
            prompt = "\n".join(
                message["content"]
                for message in payload["messages"]
                if message.get("role") == "user"
            )

        if not prompt:
            logging.info("No prompt found.")
            print(json.dumps({
                "continue": True
            }))
            return

        redacted_prompt, entities = redact_prompt(prompt)

        if entities:

            detected = "\n".join(
                f"• {entity['type']}: {entity['value']}"
                for entity in entities
            )

            message = (
                "🚫 Prompt blocked because PII was detected.\n\n"
                "Detected entities:\n"
                f"{detected}\n\n"
                "Redacted prompt:\n"
                f"{redacted_prompt}\n\n"
                "Please copy the redacted prompt above and submit it again."
            )

            response = {
                "continue": False,
                "user_message": message
            }

            logging.info(
                "Blocking prompt.\n%s",
                json.dumps(response, indent=2)
            )

            print(json.dumps(response))
            return

        logging.info("No PII detected.")

        print(json.dumps({
            "continue": True
        }))

    except Exception:
        logging.exception("HOOK FAILED")

        # Fail open
        print(json.dumps({
            "continue": True
        }))


if __name__ == "__main__":
    main()