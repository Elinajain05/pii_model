import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional

from .refinement import refine_entities
from .schemas import Entity, EntityType

logger = logging.getLogger(__name__)

RISK_WEIGHTS: dict[EntityType, float] = {
    "PAN": 0.90,
    "AADHAAR": 0.95,
    "DOB": 0.80,
    "PERSON": 0.70,
    "IFSC": 0.60,
    "ADDRESS": 0.60,
    "PASSPORT": 0.88,
    "DRIVING_LICENCE": 0.88,
    "VOTER_ID": 0.85,
    "BANK_ACCOUNT": 0.92,
    "CREDIT_CARD": 0.93,
    "UPI_ID": 0.75,
    "PHONE": 0.50,
    "EMAIL": 0.40,
    "ORG": 0.30,
}

# Refined label (from model + post-processing) → API entity type
REFINED_LABEL_MAP: dict[str, EntityType] = {
    "PERSON": "PERSON",
    "USERNAME": "PERSON",
    "ORG": "ORG",
    "ORGANIZATION": "ORG",
    "ADDRESS": "ADDRESS",
    "EMAIL": "EMAIL",
    "PHONE": "PHONE",
    "DATE_TIME": "DOB",
    "DOB": "DOB",
    "PAN": "PAN",
    "AADHAAR": "AADHAAR",
    "IFSC": "IFSC",
    "PASSPORT": "PASSPORT",
    "DRIVING_LICENCE": "DRIVING_LICENCE",
    "VOTER_ID": "VOTER_ID",
    "BANK_ACCOUNT": "BANK_ACCOUNT",
    "CREDIT_CARD": "CREDIT_CARD",
    "UPI_ID": "UPI_ID",
}

# Regex-only fallback when model is unavailable
REGEX_PATTERNS: list[tuple[EntityType, re.Pattern[str]]] = [
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("IFSC", re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")),
    ("PASSPORT", re.compile(r"\b[A-Z]\d{7}\b")),
    ("DRIVING_LICENCE", re.compile(r"\b[A-Z]{2}\d{2}\d{4}\d{7}\b")),
    ("VOTER_ID", re.compile(r"\b[A-Z]{3}\d{7}\b")),
    ("CREDIT_CARD", re.compile(r"\b(?:\d{4}[\s-]){3}\d{4}\b")),
    ("AADHAAR", re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b")),
    ("BANK_ACCOUNT", re.compile(r"\b\d{12,18}\b")),
    (
        "UPI_ID",
        re.compile(
            r"\b[A-Za-z0-9._-]+@(?:upi|paytm|oksbi|ybl|axl|ibl|icici)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "PHONE",
        re.compile(
            r"(?:\+91[\s-]?)?(?:\d{10}|\d{5}[\s-]\d{5})"
            r"|\b(?:\d{3}[\s.-]?\d{3}[\s.-]?\d{4})\b"
        ),
    ),
    (
        "EMAIL",
        re.compile(
            r"\b[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}\b",
            re.IGNORECASE,
        ),
    ),
    (
        "DOB",
        re.compile(
            r"\b(?:\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}"
            r"|\d{4}[/\-.]\d{1,2}[/\-.]\d{1,2})\b"
        ),
    ),
]


@dataclass(frozen=True)
class Span:
    type: EntityType
    value: str
    start: int
    end: int
    risk_score: float

    def overlaps(self, other: "Span") -> bool:
        return self.start < other.end and other.start < self.end


class HybridDetector:
    """Model returns raw spans; inference layer refines and maps to API entities."""

    def __init__(self, model_path: Path) -> None:
        self._model_path = model_path
        self._ner_pipe = None
        self.model_loaded = False
        self._load_model()

    def _load_model(self) -> None:
        hf_config = self._model_path / "config.json"
        if not hf_config.exists():
            logger.warning(
                "PII model not found at %s (missing config.json); regex-only mode",
                self._model_path,
            )
            return

        try:
            from transformers import (
                AutoModelForTokenClassification,
                AutoTokenizer,
                pipeline,
            )
        except ImportError:
            logger.warning("transformers not installed; regex-only mode")
            return

        try:
            tokenizer = AutoTokenizer.from_pretrained(str(self._model_path))
            model = AutoModelForTokenClassification.from_pretrained(str(self._model_path))
            self._ner_pipe = pipeline(
                "token-classification",
                model=model,
                tokenizer=tokenizer,
                aggregation_strategy="max",
            )
            self.model_loaded = True
            logger.info("Loaded Hugging Face NER model from %s", self._model_path)
        except Exception:
            logger.exception(
                "Failed to load Hugging Face model from %s; regex-only mode",
                self._model_path,
            )
            self._ner_pipe = None
            self.model_loaded = False

    def detect(self, text: str) -> List[Entity]:
        if self._ner_pipe is not None:
            raw_entities: list[dict[str, Any]] = self._ner_pipe(text)
            refined = refine_entities(text, raw_entities)
            return self._refined_to_entities(refined)

        spans = self._run_regex(text)
        spans.sort(key=lambda s: s.start)
        return [self._span_to_entity(s) for s in spans]

    def _refined_to_entities(self, refined: List[dict]) -> List[Entity]:
        entities: List[Entity] = []
        for item in refined:
            value = str(item["word"]).strip()
            api_type = REFINED_LABEL_MAP.get(item["entity_group"])
            if api_type == "EMAIL" and _is_upi_id(value):
                api_type = "UPI_ID"
            if api_type is None:
                continue

            start = int(item["start"])
            end = int(item["end"])
            if not value or end <= start:
                continue

            entities.append(
                Entity(
                    type=api_type,
                    value=value,
                    start=start,
                    end=end,
                    risk_score=RISK_WEIGHTS[api_type],
                )
            )

        return entities

    def _run_regex(self, text: str) -> List[Span]:
        found: List[Span] = []
        for entity_type, pattern in REGEX_PATTERNS:
            for match in pattern.finditer(text):
                value = match.group(0)
                if entity_type == "AADHAAR" and not _looks_like_aadhaar(
                    text, match.start(), match.end(), value
                ):
                    continue
                if entity_type == "BANK_ACCOUNT" and not _looks_like_bank_account(
                    text, match.start(), match.end(), value
                ):
                    continue
                if entity_type == "PHONE" and not _looks_like_phone(value):
                    continue
                found.append(
                    Span(
                        type=entity_type,
                        value=value,
                        start=match.start(),
                        end=match.end(),
                        risk_score=RISK_WEIGHTS[entity_type],
                    )
                )
        return _dedupe_spans(found)

    @staticmethod
    def _span_to_entity(span: Span) -> Entity:
        return Entity(
            type=span.type,
            value=span.value,
            start=span.start,
            end=span.end,
            risk_score=span.risk_score,
        )


def _dedupe_spans(spans: List[Span]) -> List[Span]:
    if not spans:
        return []
    ordered = sorted(spans, key=lambda s: (s.start, -(s.end - s.start)))
    kept: List[Span] = []
    for span in ordered:
        if any(span.overlaps(k) for k in kept):
            continue
        kept.append(span)
    return kept


def _looks_like_aadhaar(text: str, start: int, end: int, value: str) -> bool:
    digits = re.sub(r"\D", "", value)
    if len(digits) != 12 or digits[0] in {"0", "1"}:
        return False
    if start > 0 and text[start - 1].isalnum():
        return False
    if end < len(text) and text[end].isalnum():
        return False
    # Prefix of a spaced 16-digit credit card.
    if re.match(r"[\s-]\d{4}\b", text[end:]):
        return False
    return True


def _looks_like_bank_account(text: str, start: int, end: int, value: str) -> bool:
    digits = re.sub(r"\D", "", value)
    if not (12 <= len(digits) <= 18):
        return False
    if start > 0 and text[start - 1].isalpha():
        return False
    if end < len(text) and text[end].isalnum():
        return False
    return True

def _looks_like_phone(value: str) -> bool:
    digits = re.sub(r"\D", "", value)
    if len(digits) < 10:
        return False
    if len(digits) > 10 and not digits.startswith("91"):
        return False
    return True


_UPI_ID_PATTERN = re.compile(
    r"^[A-Za-z0-9._-]+@(?:upi|paytm|oksbi|ybl|axl|ibl|icici)$",
    re.IGNORECASE,
)


def _is_upi_id(value: str) -> bool:
    return bool(_UPI_ID_PATTERN.match(value))
