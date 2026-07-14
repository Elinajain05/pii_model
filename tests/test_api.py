import ast
import csv
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from server.main import app
from server.modules.pii.service import HybridDetector

DATASET_PATH = Path("/Users/elina.jain/Downloads/pii_dataset.csv")
REPO_ROOT = Path(__file__).resolve().parent.parent


def _parse_privacy_mask(raw: str) -> list[dict]:
    """Parse dataset privacy_mask field (list of dicts, often multiline)."""
    cleaned = re.sub(r"\}\s*\n\s*\{", "}, {", raw.strip())
    return ast.literal_eval(cleaned)


@pytest.fixture
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def detector() -> HybridDetector:
    return HybridDetector(REPO_ROOT / "storage" / "models" / "ner_model")


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is False


def test_detect_missing_text(client: TestClient) -> None:
    response = client.post("/v1/pii/detect", json={})
    assert response.status_code == 422


def test_detect_email_and_phone(client: TestClient) -> None:
    text = "Contact user@gmail.com or call +91 9876543210 for PAN ABCDE1234F."
    response = client.post("/v1/pii/detect", json={"text": text})
    assert response.status_code == 200
    entities = response.json()["entities"]
    types = {e["type"] for e in entities}
    assert "EMAIL" in types
    assert "PHONE" in types
    assert "PAN" in types
    for entity in entities:
        assert text[entity["start"] : entity["end"]] == entity["value"]
        assert 0.0 <= entity["risk_score"] <= 1.0


def test_detect_empty_entities(client: TestClient) -> None:
    response = client.post("/v1/pii/detect", json={"text": "No sensitive data here."})
    assert response.status_code == 200
    assert response.json()["entities"] == []


def test_driving_licence_not_misclassified_as_bank_account(client: TestClient) -> None:
    """KA-prefixed DL digit runs must not become BANK_ACCOUNT."""
    text = (
        "His driving licence number is KA0120230012345, "
        "and his bank account is 1234567890123456."
    )
    response = client.post("/v1/pii/detect", json={"text": text})
    assert response.status_code == 200
    entities = response.json()["entities"]

    by_type = {}
    for entity in entities:
        by_type.setdefault(entity["type"], []).append(entity["value"])

    assert "KA0120230012345" in by_type.get("DRIVING_LICENCE", [])
    assert "1234567890123456" in by_type.get("BANK_ACCOUNT", [])
    assert not any("012023" in value for value in by_type.get("BANK_ACCOUNT", []))


def test_person_trailing_for_verification_stripped() -> None:
    """Trailing prose after a name must not stay inside PERSON."""
    from server.modules.pii.refinement import refine_entities

    cases = [
        "profile of Rahul Sharma for verification, communication.",
        "profile of Rahul Sharma, for verification, communication.",
    ]
    for text in cases:
        start = text.index("Rahul Sharma")
        end = text.index("verification") + len("verification")
        raw = [
            {
                "entity_group": "PERSON",
                "word": text[start:end],
                "score": 0.95,
                "start": start,
                "end": end,
            }
        ]
        persons = [
            e for e in refine_entities(text, raw) if e["entity_group"] == "PERSON"
        ]
        assert len(persons) == 1, text
        assert persons[0]["word"] == "Rahul Sharma", text


def test_repeated_person_mentions_kept() -> None:
    """Second cleaned Rahul Sharma mention must not be dropped by dedupe."""
    from server.modules.pii.refinement import refine_entities

    text = (
        "Rahul Sharma is an Indian resident. "
        "profile of Rahul Sharma, for verification, communication."
    )
    first = text.index("Rahul Sharma")
    second = text.rindex("Rahul Sharma")
    raw = [
        {
            "entity_group": "PERSON",
            "word": "Rahul Sharma",
            "score": 0.99,
            "start": first,
            "end": first + 12,
        },
        {
            "entity_group": "PERSON",
            "word": "Rahul Sharma, for verification",
            "score": 0.95,
            "start": second,
            "end": text.index(",", second + 12),
        },
    ]
    persons = [e for e in refine_entities(text, raw) if e["entity_group"] == "PERSON"]
    assert len(persons) == 2
    assert {e["word"] for e in persons} == {"Rahul Sharma"}
    assert {e["start"] for e in persons} == {first, second}


def test_dataset_sample_input_output_shape(client: TestClient) -> None:
    """Use dummy CSV row: source_text in, span-like entities out."""
    if not DATASET_PATH.exists():
        pytest.skip("pii_dataset.csv not available")

    with DATASET_PATH.open(encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))

    source_text = row["source_text"]
    expected_spans = _parse_privacy_mask(row["privacy_mask"])

    response = client.post("/v1/pii/detect", json={"text": source_text})
    assert response.status_code == 200
    entities = response.json()["entities"]

    for entity in entities:
        assert source_text[entity["start"] : entity["end"]] == entity["value"]
        assert entity["type"] in {
            "PAN",
            "AADHAAR",
            "DOB",
            "PERSON",
            "IFSC",
            "ADDRESS",
            "PHONE",
            "EMAIL",
            "ORG",
            "PASSPORT",
            "DRIVING_LICENCE",
            "VOTER_ID",
            "BANK_ACCOUNT",
            "CREDIT_CARD",
            "UPI_ID",
        }

    # Contract output is superset/subset of training labels; EMAIL rows should still hit regex.
    if any(span["label"] == "EMAIL" for span in expected_spans):
        detected_types = {e["type"] for e in entities}
        assert "EMAIL" in detected_types
