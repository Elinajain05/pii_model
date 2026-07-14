import logging

from fastapi import APIRouter, HTTPException, Request

from server.config import MAX_TEXT_LENGTH
from server.modules.pii.schemas import DetectRequest, DetectResponse
from server.modules.pii.service import HybridDetector

logger = logging.getLogger(__name__)

router = APIRouter()


def _get_detector(request: Request) -> HybridDetector:
    detector: HybridDetector | None = getattr(request.app.state, "detector", None)
    if detector is None:
        raise HTTPException(status_code=500, detail="PII detector not initialized")
    return detector


@router.post("/detect", response_model=DetectResponse)
def detect_pii(payload: DetectRequest, request: Request) -> DetectResponse:
    text = payload.text
    if len(text) > MAX_TEXT_LENGTH:
        raise HTTPException(
            status_code=422,
            detail=f"text exceeds maximum length of {MAX_TEXT_LENGTH} characters",
        )

    detector = _get_detector(request)
    try:
        entities = detector.detect(text)
    except Exception:
        logger.exception("PII detection failed")
        raise HTTPException(status_code=500, detail="PII detection failed") from None

    return DetectResponse(entities=entities)
