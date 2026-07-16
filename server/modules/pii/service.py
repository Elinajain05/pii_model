import logging
import re
from pathlib import Path
from typing import Any, List

from .refinement import extract_priority_entities, is_clock_time_only, refine_entities
from .schemas import Entity, EntityType

logger = logging.getLogger(__name__)

RISK_WEIGHTS: dict[EntityType, float] = {
    "PAN": 0.90,
    "AADHAAR": 0.95,
    "DATE": 0.80,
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
    "DATE_TIME": "DATE",
    "DATE": "DATE",
    "DOB": "DATE",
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


class HybridDetector:
    """Regex-first structured pass, then NER fills gaps the regex missed."""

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
        # 1) Structured regex + labeled fields claim spans first.
        priority = self._refined_to_entities(extract_priority_entities(text))

        if self._ner_pipe is None:
            return sorted(priority, key=lambda e: e.start)

        # 2) Model only contributes spans not already claimed.
        raw_entities: list[dict[str, Any]] = self._ner_pipe(text)
        refined = refine_entities(text, raw_entities, supplement=False)
        model_entities = self._refined_to_entities(refined)
        return _merge_priority_first(priority, model_entities)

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
            if api_type == "DATE" and is_clock_time_only(value):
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


def _merge_priority_first(
    priority: List[Entity], secondary: List[Entity]
) -> List[Entity]:
    """Keep regex/labeled hits; add model spans only where they do not overlap."""
    kept = list(priority)
    for entity in secondary:
        if any(
            entity.start < other.end and other.start < entity.end for other in kept
        ):
            continue
        kept.append(entity)
    return sorted(kept, key=lambda e: e.start)


_UPI_ID_PATTERN = re.compile(
    r"^[A-Za-z0-9._-]+@(?:upi|paytm|oksbi|ybl|axl|ibl|icici)$",
    re.IGNORECASE,
)


def _is_upi_id(value: str) -> bool:
    return bool(_UPI_ID_PATTERN.match(value))
