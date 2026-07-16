"""Post-processing for raw NER model output (ported from pii_ner_final test.py)."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Pattern, Set, Tuple

NAME_LABELS: Set[str] = {"PERSON", "USERNAME"}
STRUCTURED_LABELS: Set[str] = {
    "EMAIL",
    "PHONE",
    "DATE_TIME",
    "ID_NUMBER",
    "CREDENTIAL",
    "PAN",
    "AADHAAR",
    "PASSPORT",
    "DRIVING_LICENCE",
    "VOTER_ID",
    "IFSC",
    "CREDIT_CARD",
    "BANK_ACCOUNT",
    "UPI_ID",
}

STRUCTURED_EXTRACTORS: Dict[str, Pattern[str]] = {
    "EMAIL": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "PHONE": re.compile(
        r"(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}|\b\d{10}\b"
    ),
    "DATE_TIME": re.compile(
        r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2}"
    ),
    "ID_NUMBER": re.compile(
        r"\d{3}-\d{2}-\d{4}|\d{4}[\s-]?\d{4}[\s-]?\d{4}|[A-Z]{5}\d{4}[A-Z]|\d{9,18}"
    ),
    "CREDENTIAL": re.compile(
        r"\d{3}-\d{2}-\d{4}|\d{4}[\s-]?\d{4}[\s-]?\d{4}|[A-Z]{5}\d{4}[A-Z]|\d{9,18}"
    ),
}

SUPPLEMENTAL_PII_RULES: List[Tuple[str, Pattern[str]]] = [
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("PASSPORT", re.compile(r"\b[A-Z]\d{7}\b")),
    ("DRIVING_LICENCE", re.compile(r"\b[A-Z]{2}\d{2}\d{4}\d{7}\b")),
    ("VOTER_ID", re.compile(r"\b[A-Z]{3}\d{7}\b")),
    ("IFSC", re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")),
    # Credit card before Aadhaar: 16-digit 4-4-4-4 must not be clipped to 12-digit Aadhaar.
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
]

# Structured pass run before the model (IDs + contact + dates).
PRIORITY_PII_RULES: List[Tuple[str, Pattern[str]]] = [
    *SUPPLEMENTAL_PII_RULES,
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
        "DATE_TIME",
        re.compile(
            r"\b(?:\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}"
            r"|\d{4}[/\-.]\d{1,2}[/\-.]\d{1,2})\b"
        ),
    ),
]

LABELED_FIELD_LINE = re.compile(
    r"^(?P<field>PAN|Aadhaar|Passport|Driving Licence|Voter ID|Bank Account|IFSC|"
    r"Credit Card|UPI ID|Date of Birth|Phone|Alternate Phone|Email|Name|Address)"
    r"\s*:\s*(?P<value>.+?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)

FIELD_TO_LABEL = {
    "pan": "PAN",
    "aadhaar": "AADHAAR",
    "passport": "PASSPORT",
    "driving licence": "DRIVING_LICENCE",
    "voter id": "VOTER_ID",
    "bank account": "BANK_ACCOUNT",
    "ifsc": "IFSC",
    "credit card": "CREDIT_CARD",
    "upi id": "UPI_ID",
    "date of birth": "DATE_TIME",
    "phone": "PHONE",
    "alternate phone": "PHONE",
    "email": "EMAIL",
    "name": "PERSON",
    "address": "ADDRESS",
}

LEADING_FIELD_LABEL = re.compile(
    r"^(?:applicant|name|email|telephone|phone|address|city|state|postal(?:\s+code)?)"
    r"[\s:]+",
    re.IGNORECASE,
)

TRAILING_NOISE = re.compile(
    r"[\s,;:]+(?:my|and|or|is|the|i|am|from|here|in|at|till|for|to|with|on|"
    r"who|whose|which|that|number|email|address|passport|license|licence|"
    r"driver(?:'s)?|social|security|birth|date|of)\b.*$",
    re.IGNORECASE,
)

NAME_STOPWORDS = {
    "and", "or", ",", "is", "my", "the", "from", "in", "at", "till", "here", "am", "i",
    "for", "to", "with", "has", "have", "on", "who", "whose", "which", "that", "of",
    "name", "email", "phone", "address", "city", "state", "applicant", "number",
    "met", "was", "were", "went", "said", "lives", "works", "called", "born",
}
NAME_WORD = re.compile(r"^[A-Za-z][A-Za-z'.-]*$")
NEXT_NAME_WORD = re.compile(r"\s+([A-Za-z][A-Za-z'.-]+)")

# Reclassify generic ID_NUMBER/CREDENTIAL model spans into a specific PII type by value.
ID_RECLASSIFY_RULES: List[Tuple[str, Pattern[str]]] = [
    ("PAN", re.compile(r"^[A-Z]{5}\d{4}[A-Z]$")),
    ("IFSC", re.compile(r"^[A-Z]{4}0[A-Z0-9]{6}$")),
    ("DRIVING_LICENCE", re.compile(r"^[A-Z]{2}\d{2}\d{4}\d{7}$")),
    ("VOTER_ID", re.compile(r"^[A-Z]{3}\d{7}$")),
    ("PASSPORT", re.compile(r"^[A-Z]\d{7}$")),
    ("CREDIT_CARD", re.compile(r"^(?:\d{4}[\s-]){3}\d{4}$")),
    ("AADHAAR", re.compile(r"^\d{4}[\s-]?\d{4}[\s-]?\d{4}$")),
    ("BANK_ACCOUNT", re.compile(r"^\d{12,18}$")),
]

SUPPLEMENTAL_FIELD_LABELS = {
    "PAN",
    "AADHAAR",
    "PASSPORT",
    "DRIVING_LICENCE",
    "VOTER_ID",
    "IFSC",
    "CREDIT_CARD",
    "BANK_ACCOUNT",
    "UPI_ID",
}


def extract_priority_entities(text: str) -> List[dict]:
    """Regex + labeled-field pass. Runs before the model; wins on overlaps."""
    labeled = _extract_labeled_fields(text)
    fallbacks = _extract_pattern_fallbacks(text, labeled, rules=PRIORITY_PII_RULES)
    merged = _drop_overridden_by_patterns(labeled, fallbacks)
    merged.extend(fallbacks)
    merged = _drop_partial_id_fragments(merged)
    merged = _resolve_overlaps(merged)

    seen: Set[Tuple[str, int, int]] = set()
    unique: List[dict] = []
    for entity in sorted(merged, key=lambda item: item["start"]):
        key = (entity["entity_group"], entity["start"], entity["end"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(entity)
    return unique


def refine_entities(
    text: str,
    raw_entities: List[dict],
    *,
    supplement: bool = True,
) -> List[dict]:
    """Refine raw model spans. Optionally merge labeled-field/regex fallbacks."""
    sorted_raw = sorted(raw_entities, key=lambda item: item["start"])
    refined: List[dict] = []

    for index, raw in enumerate(sorted_raw):
        limit_end = (
            sorted_raw[index + 1]["start"]
            if index + 1 < len(sorted_raw)
            else len(text)
        )
        entity = _extract_entity(text, raw, limit_end)
        if entity:
            refined.append(entity)

    refined = _merge_adjacent_names(refined, text)
    refined = _merge_digit_id_fragments(refined, text)
    refined = _drop_field_name_noise(refined)
    refined = _resolve_overlaps(refined)

    seen: Set[Tuple[str, int, int]] = set()
    unique: List[dict] = []
    for entity in refined:
        # Same value at different offsets (two "Rahul Sharma") must both remain.
        key = (entity["entity_group"], entity["start"], entity["end"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(entity)

    if not supplement:
        return unique
    return _supplement_entities(text, unique)


def _normalize_label(label: str) -> str:
    if label == "USERNAME":
        return "PERSON"
    if label == "ORGANIZATION":
        return "ORG"
    return label


def _extract_structured_value(label: str, span_text: str) -> Optional[str]:
    pattern = STRUCTURED_EXTRACTORS.get(label)
    if not pattern:
        return None
    match = pattern.search(span_text)
    return match.group(0) if match else None


def _clean_text_span(span_text: str) -> str:
    cleaned = span_text.split("\n", 1)[0]
    cleaned = LEADING_FIELD_LABEL.sub("", cleaned)
    cleaned = TRAILING_NOISE.sub("", cleaned)
    return cleaned.strip(" ,;:\t")


# Model labels that often steal structured Indian IDs (esp. Aadhaar).
# Do NOT include CREDIT_CARD / BANK_ACCOUNT — Aadhaar must not override those.
_MISLABEL_CANDIDATES = {
    "PHONE",
    "DATE_TIME",
    "ID_NUMBER",
    "CREDENTIAL",
    "O",
    "MISC",
    "OTHER",
}


def _refine_label(text: str, start: int, label: str, value: str) -> str:
    context = text[max(0, start - 50) : start].lower()
    end = start + len(value)

    # Format beats misleading model labels (e.g. 12-digit Aadhaar tagged as PHONE).
    specific = _reclassify_id(value)
    if specific == "AADHAAR" and not _looks_like_aadhaar(text, start, end, value):
        specific = None
    if specific == "BANK_ACCOUNT" and not _looks_like_bank_account(
        text, start, end, value
    ):
        specific = None
    if specific and label in _MISLABEL_CANDIDATES:
        return specific

    # Model often tags DL digit runs as BANK_ACCOUNT (e.g. KA0120230012345 → 012023...).
    if label == "BANK_ACCOUNT" and not _looks_like_bank_account(text, start, end, value):
        return "ID_NUMBER"

    if label in {"ID_NUMBER", "CREDENTIAL"}:
        if re.fullmatch(r"\d{10}", value):
            if any(word in context for word in ("phone", "mobile", "telephone", "tel")):
                return "PHONE"
            if any(
                word in context
                for word in ("license", "licence", "passport", "social", "security", "ssn", "id")
            ):
                return "ID_NUMBER"

    if label == "PHONE" and re.fullmatch(r"\d{3}-\d{2}-\d{4}", value):
        return "ID_NUMBER"

    if any(word in context for word in ("aadhaar", "aadhar", "adhaar")):
        aadhaar = _reclassify_id(value)
        if aadhaar == "AADHAAR" and _looks_like_aadhaar(text, start, end, value):
            return "AADHAAR"

    return label


def _reclassify_id(value: str) -> Optional[str]:
    compact = value.strip()
    for label, pattern in ID_RECLASSIFY_RULES:
        if pattern.match(compact):
            if label == "AADHAAR" and not _aadhaar_digits_valid(compact):
                continue
            return label
    return None


def _aadhaar_digits_valid(value: str) -> bool:
    """UIDAI Aadhaar: exactly 12 digits, first digit 2-9."""
    digits = re.sub(r"\D", "", value)
    return len(digits) == 12 and digits[0] not in {"0", "1"}


def _looks_like_aadhaar(text: str, start: int, end: int, value: str) -> bool:
    """Reject Aadhaar when the span is really a card / licence / account fragment."""
    if not _aadhaar_digits_valid(value):
        return False
    # Embedded in a longer alphanumeric ID (e.g. driving licence KA0120...).
    if start > 0 and text[start - 1].isalnum():
        return False
    if end < len(text) and text[end].isalnum():
        return False
    # Prefix of a 16-digit credit card (4-4-4-4).
    if re.match(r"[\s-]\d{4}\b", text[end:]):
        return False
    return True


def _looks_like_bank_account(text: str, start: int, end: int, value: str) -> bool:
    """Reject bank accounts that are really fragments of alphanumeric IDs (e.g. DL)."""
    digits = re.sub(r"\D", "", value)
    if not (12 <= len(digits) <= 18):
        return False
    # Digits glued to a letter prefix/suffix (KA0120230012345 → 012023001234).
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


# Clock times are not PII; keep calendar dates only.
_CLOCK_TIME_ONLY = re.compile(
    r"""^
    \s*
    (?:
        \d{1,2}:\d{2}(?::\d{2})?(?:\s*[ap]m)?   # 4:00, 4:00:00, 4:00 pm
      | \d{1,2}\s*[ap]m                         # 4pm, 4 am
    )
    \s*$
    """,
    re.IGNORECASE | re.VERBOSE,
)


def is_clock_time_only(value: str) -> bool:
    """True for time-of-day values like '4:00 pm' / '4am' (not calendar dates)."""
    return bool(_CLOCK_TIME_ONLY.match(value or ""))


def _expand_alnum_token(text: str, start: int, end: int) -> Tuple[int, int, str]:
    """Grow a span to the full contiguous alphanumeric token (e.g. KA + digits)."""
    while start > 0 and text[start - 1].isalnum():
        start -= 1
    while end < len(text) and text[end].isalnum():
        end += 1
    return start, end, text[start:end]

def _extend_name_end(
    text: str, start: int, end: int, limit_end: int, max_words: int = 4
) -> int:
    newline = text.find("\n", start)
    if newline != -1:
        limit_end = min(limit_end, newline)

    end = min(end, limit_end)
    current_words = text[start:end].split()

    while len(current_words) < max_words and end < limit_end:
        if end < len(text) and text[end] in ",.;:\n":
            break

        match = NEXT_NAME_WORD.match(text[end:])
        if not match:
            break

        word = match.group(1)
        after = end + match.end()
        if after < len(text) and text[after] == "@":
            break
        if word.lower() in NAME_STOPWORDS or not NAME_WORD.match(word):
            break

        end = after
        current_words.append(word)

        if end < len(text) and text[end] in ",.;:\n":
            break

    return end


def _extract_entity(text: str, entity: dict, limit_end: int) -> Optional[dict]:
    start = entity.get("start")
    end = entity.get("end")
    if start is None or end is None:
        return None

    label = _normalize_label(entity["entity_group"])
    span_text = text[start:end]

    # ID_NUMBER scrapers strip letter prefixes (KA0120... → 0120...), mislabeling DLs
    # as bank accounts. Prefer the full alphanumeric token when it matches a known ID.
    if label in {"ID_NUMBER", "CREDENTIAL", "BANK_ACCOUNT"}:
        exp_start, exp_end, expanded = _expand_alnum_token(text, start, end)
        specific = _reclassify_id(expanded)
        if specific and specific != "BANK_ACCOUNT":
            return {
                "entity_group": specific,
                "word": expanded,
                "score": float(entity["score"]),
                "start": exp_start,
                "end": exp_end,
            }

    if label in STRUCTURED_LABELS:
        value = _extract_structured_value(label, span_text) or _clean_text_span(span_text)
        if value and value in span_text:
            value_offset = span_text.find(value)
            start = start + value_offset
            end = start + len(value)
        else:
            end = start + len(span_text)
    elif label in NAME_LABELS:
        end = _extend_name_end(text, start, end, limit_end)
        span = text[start:end]
        value = _clean_text_span(span)
        if value and value in span:
            end = start + span.find(value) + len(value)
    else:
        value = _clean_text_span(span_text)

    if not value:
        return None

    label = _refine_label(text, start, label, value)
    if label == "BANK_ACCOUNT" and not _looks_like_bank_account(
        text, start, end, value
    ):
        return None
    # Model DATE_TIME often covers clock times; those are not PII.
    if label in {"DATE_TIME", "DATE", "DOB"} and is_clock_time_only(value):
        return None

    return {
        "entity_group": label,
        "word": value,
        "score": float(entity["score"]),
        "start": start,
        "end": end,
    }


def _merge_adjacent_names(entities: List[dict], text: str) -> List[dict]:
    if not entities:
        return []

    merged: List[dict] = []
    current = entities[0].copy()

    for nxt in entities[1:]:
        same_name_type = current["entity_group"] == "PERSON" and nxt["entity_group"] == "PERSON"
        gap_text = text[current["end"] : nxt["start"]]
        if same_name_type and gap_text and gap_text.strip() == "":
            current["end"] = nxt["end"]
            span = text[current["start"] : current["end"]]
            cleaned = _clean_text_span(span)
            current["word"] = cleaned
            if cleaned and cleaned in span:
                current["end"] = current["start"] + span.find(cleaned) + len(cleaned)
            current["score"] = max(current["score"], nxt["score"])
            continue

        merged.append(current)
        current = nxt.copy()

    merged.append(current)
    return merged


_DIGIT_FRAGMENT_LABELS = {"ID_NUMBER", "CREDENTIAL", "PHONE"}
_FIELD_NAME_NOISE = re.compile(
    r"^(?:aadhaar|aadhar|adhaar|pan|passport|ifsc|phone|email|upi)$",
    re.IGNORECASE,
)

# Prefer complete structured IDs over fragmented model spans in overlap resolution.
_LABEL_PRIORITY: Dict[str, int] = {
    "CREDIT_CARD": 110,
    "DRIVING_LICENCE": 110,
    "BANK_ACCOUNT": 105,
    "AADHAAR": 100,
    "PAN": 100,
    "PASSPORT": 95,
    "VOTER_ID": 95,
    "IFSC": 95,
    "UPI_ID": 85,
    "EMAIL": 80,
    "PHONE": 50,
    "DATE_TIME": 45,
    "DATE": 45,
    "DOB": 45,
    "PERSON": 40,
    "ORG": 40,
    "ADDRESS": 40,
    "ID_NUMBER": 20,
    "CREDENTIAL": 20,
}


def _is_digit_fragment(entity: dict) -> bool:
    if entity["entity_group"] not in _DIGIT_FRAGMENT_LABELS:
        return False
    return bool(re.search(r"\d", entity["word"]))


def _merge_digit_id_fragments(entities: List[dict], text: str) -> List[dict]:
    """Join split Aadhaar/card digit spans the model emits as separate ID tokens."""
    if not entities:
        return []

    ordered = sorted(entities, key=lambda item: item["start"])
    merged: List[dict] = []
    index = 0

    while index < len(ordered):
        current = ordered[index].copy()
        if not _is_digit_fragment(current):
            merged.append(current)
            index += 1
            continue

        next_index = index + 1
        while next_index < len(ordered):
            nxt = ordered[next_index]
            if not _is_digit_fragment(nxt):
                break
            gap = text[current["end"] : nxt["start"]]
            if not re.fullmatch(r"[\s-]*", gap or ""):
                break
            current["end"] = nxt["end"]
            current["word"] = text[current["start"] : current["end"]].strip()
            current["score"] = max(float(current["score"]), float(nxt["score"]))
            next_index += 1

        specific = _reclassify_id(current["word"])
        if specific == "AADHAAR" and not _looks_like_aadhaar(
            text, current["start"], current["end"], current["word"]
        ):
            specific = None
        # Digits glued to letters (e.g. KA0120...) are licence/IDs, not bank accounts.
        if specific == "BANK_ACCOUNT":
            exp_start, exp_end, expanded = _expand_alnum_token(
                text, current["start"], current["end"]
            )
            expanded_label = _reclassify_id(expanded)
            if expanded_label and expanded_label != "BANK_ACCOUNT":
                current["entity_group"] = expanded_label
                current["word"] = expanded
                current["start"] = exp_start
                current["end"] = exp_end
                merged.append(current)
                index = next_index
                continue
            if not _looks_like_bank_account(
                text, current["start"], current["end"], current["word"]
            ):
                specific = None
        if specific:
            current["entity_group"] = specific
        merged.append(current)
        index = next_index

    return merged

def _drop_field_name_noise(entities: List[dict]) -> List[dict]:
    """Drop spans that are only field labels like 'ADHAAR', not the ID value."""
    return [
        entity
        for entity in entities
        if not (
            entity["entity_group"] in {"ID_NUMBER", "CREDENTIAL"}
            and _FIELD_NAME_NOISE.match(entity["word"].strip())
        )
    ]


def _resolve_overlaps(entities: List[dict]) -> List[dict]:
    ordered = sorted(
        entities,
        key=lambda item: (
            -_LABEL_PRIORITY.get(
                item["entity_group"],
                55 if item["entity_group"] in STRUCTURED_LABELS else 0,
            ),
            -(item["end"] - item["start"]),
            -item["score"],
        ),
    )
    kept: List[dict] = []

    for entity in ordered:
        if any(
            entity["start"] < other["end"] and other["start"] < entity["end"]
            for other in kept
        ):
            continue
        kept.append(entity)

    return sorted(kept, key=lambda item: item["start"])


def _span_overlap_ratio(start: int, end: int, entity: dict) -> float:
    overlap = max(0, min(end, entity["end"]) - max(start, entity["start"]))
    span_len = max(end - start, 1)
    return overlap / span_len


def _entity_contained_ratio(entity: dict, start: int, end: int) -> float:
    """Fraction of *entity* covered by [start, end)."""
    overlap = max(0, min(end, entity["end"]) - max(start, entity["start"]))
    entity_len = max(entity["end"] - entity["start"], 1)
    return overlap / entity_len


def _is_mostly_covered(
    start: int, end: int, entities: List[dict], threshold: float = 0.6
) -> bool:
    return any(_span_overlap_ratio(start, end, entity) >= threshold for entity in entities)


def _extract_labeled_fields(text: str) -> List[dict]:
    supplemental: List[dict] = []

    for match in LABELED_FIELD_LINE.finditer(text):
        field = match.group("field").lower()
        label = FIELD_TO_LABEL.get(field)
        if not label:
            continue

        value = match.group("value").strip()
        if label in STRUCTURED_LABELS and label not in SUPPLEMENTAL_FIELD_LABELS:
            extracted = _extract_structured_value(label, value) or value
        else:
            rule = next(
                (pattern for rule_label, pattern in SUPPLEMENTAL_PII_RULES if rule_label == label),
                None,
            )
            extracted = rule.search(value).group(0) if rule and rule.search(value) else value

        if not extracted:
            continue

        value_start = match.start("value") + (value.find(extracted) if extracted in value else 0)
        supplemental.append(
            {
                "entity_group": label,
                "word": extracted,
                "score": 1.0,
                "start": value_start,
                "end": value_start + len(extracted),
            }
        )

    return supplemental


def _extract_pattern_fallbacks(
    text: str,
    entities: List[dict],
    rules: Optional[List[Tuple[str, Pattern[str]]]] = None,
) -> List[dict]:
    supplemental: List[dict] = []

    for label, pattern in rules or SUPPLEMENTAL_PII_RULES:
        for match in pattern.finditer(text):
            start, end = match.start(), match.end()
            value = match.group(0)
            if label == "AADHAAR" and not _looks_like_aadhaar(text, start, end, value):
                continue
            if label == "BANK_ACCOUNT" and not _looks_like_bank_account(
                text, start, end, value
            ):
                continue
            if label == "PHONE" and not _looks_like_phone(value):
                continue
            covering = [
                e
                for e in entities + supplemental
                if _span_overlap_ratio(start, end, e) >= 0.6
            ]
            if covering and not _can_override_covering(label, covering):
                continue

            supplemental.append(
                {
                    "entity_group": label,
                    "word": value,
                    "score": 0.95,
                    "start": start,
                    "end": end,
                }
            )

    return supplemental


def _can_override_covering(pattern_label: str, covering: List[dict]) -> bool:
    """Allow strong ID regexes to displace weak/generic or false bank fragments."""
    if pattern_label not in SUPPLEMENTAL_FIELD_LABELS:
        return False
    if pattern_label == "BANK_ACCOUNT":
        return all(e["entity_group"] in _MISLABEL_CANDIDATES for e in covering)
    # DL/PAN/etc. may displace a digit-run mislabeled as BANK_ACCOUNT.
    weak = _MISLABEL_CANDIDATES | {"BANK_ACCOUNT"}
    return all(e["entity_group"] in weak for e in covering)


def _drop_overridden_by_patterns(
    entities: List[dict], fallbacks: List[dict]
) -> List[dict]:
    kept: List[dict] = []
    for entity in entities:
        overridden = False
        for fb in fallbacks:
            # Drop fragments mostly contained inside a stronger pattern match.
            if _entity_contained_ratio(entity, fb["start"], fb["end"]) < 0.6:
                continue
            if entity["entity_group"] in _MISLABEL_CANDIDATES:
                overridden = True
                break
            if (
                entity["entity_group"] == "BANK_ACCOUNT"
                and fb["entity_group"] != "BANK_ACCOUNT"
                and fb["entity_group"] in SUPPLEMENTAL_FIELD_LABELS
            ):
                overridden = True
                break
        if not overridden:
            kept.append(entity)
    return kept

def _drop_partial_id_fragments(entities: List[dict]) -> List[dict]:
    full_values = {
        entity["word"].replace(" ", "").replace("-", "")
        for entity in entities
        if entity["entity_group"] in {"AADHAAR", "CREDIT_CARD", "BANK_ACCOUNT"}
    }

    cleaned: List[dict] = []
    for entity in entities:
        if entity["entity_group"] in {"ID_NUMBER", "CREDENTIAL", "PHONE"}:
            compact = entity["word"].replace(" ", "").replace("-", "")
            if any(
                compact in full and compact != full and len(compact) < len(full)
                for full in full_values
            ):
                continue
        cleaned.append(entity)

    return cleaned


def _supplement_entities(text: str, entities: List[dict]) -> List[dict]:
    labeled = _extract_labeled_fields(text)
    merged = entities + labeled
    fallbacks = _extract_pattern_fallbacks(text, merged)
    merged = _drop_overridden_by_patterns(merged, fallbacks)
    merged.extend(fallbacks)
    merged = _drop_partial_id_fragments(merged)
    merged = _resolve_overlaps(merged)

    seen: Set[Tuple[str, int, int]] = set()
    unique: List[dict] = []
    for entity in sorted(merged, key=lambda item: item["start"]):
        key = (entity["entity_group"], entity["start"], entity["end"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(entity)

    return unique
