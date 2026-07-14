import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from pydantic import BaseModel

from server.config import PII_MODEL_PATH, PORT
from server.middleware import register_middleware
from server.modules.pii.router import router as pii_router
from server.modules.pii.service import HybridDetector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    detector = HybridDetector(PII_MODEL_PATH)
    app.state.detector = detector
    logger.info(
        "PII detector ready (model_loaded=%s, model_path=%s)",
        detector.model_loaded,
        PII_MODEL_PATH,
    )
    yield
    app.state.detector = None


app = FastAPI(
    title="PII Inference Layer",
    description="Stateless PII detection server for pre-LLM prompt scanning.",
    version="1.0.0",
    lifespan=lifespan,
)

register_middleware(app)
app.include_router(pii_router, prefix="/v1/pii")


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    detector: HybridDetector | None = getattr(request.app.state, "detector", None)
    return HealthResponse(
        status="ok",
        model_loaded=bool(detector and detector.model_loaded),
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server.main:app", host="0.0.0.0", port=PORT, reload=False)
