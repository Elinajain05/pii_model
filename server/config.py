import os
from pathlib import Path

# Repo root: pii-model/
REPO_ROOT = Path(__file__).resolve().parent.parent

PORT: int = int(os.getenv("PORT", "8000"))
PII_MODEL_PATH: Path = Path(
    os.getenv(
        "PII_MODEL_PATH",
        "/Users/elina.jain/Desktop/pii_ner_final (1)",
    )
)
MAX_TEXT_LENGTH: int = 32_000
