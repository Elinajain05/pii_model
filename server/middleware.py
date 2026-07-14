import logging
import time
import uuid

from fastapi import FastAPI, Request, Response
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from server.config import MAX_TEXT_LENGTH

logger = logging.getLogger(__name__)


class RequestLoggingMiddleware(BaseHTTPMiddleware):
  async def dispatch(
      self, request: Request, call_next: RequestResponseEndpoint
  ) -> Response:
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "%s %s status=%s duration_ms=%.2f request_id=%s",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
        request_id,
    )
    response.headers["X-Request-ID"] = request_id
    return response


class MaxBodySizeMiddleware(BaseHTTPMiddleware):
  """Reject oversized JSON bodies before they hit handlers."""

  async def dispatch(
      self, request: Request, call_next: RequestResponseEndpoint
  ) -> Response:
    if request.method == "POST" and request.url.path.endswith("/detect"):
      content_length = request.headers.get("content-length")
      if content_length is not None:
        try:
          if int(content_length) > MAX_TEXT_LENGTH + 512:
            return Response(
                content='{"detail":"request body too large"}',
                status_code=413,
                media_type="application/json",
            )
        except ValueError:
          pass
    return await call_next(request)


def register_middleware(app: FastAPI) -> None:
  app.add_middleware(MaxBodySizeMiddleware)
  app.add_middleware(RequestLoggingMiddleware)
