from typing import List, Literal

from pydantic import BaseModel, Field

EntityType = Literal[
    "PAN",
    "AADHAAR",
    "DATE",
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
]


class DetectRequest(BaseModel):
    text: str = Field(..., description="Raw user prompt, UTF-8, max 32,000 chars")

class Entity(BaseModel):
    type: EntityType
    value: str
    start: int = Field(..., ge=0)
    end: int = Field(..., gt=0)
    risk_score: float = Field(..., ge=0.0, le=1.0)


class DetectResponse(BaseModel):
    entities: List[Entity]
