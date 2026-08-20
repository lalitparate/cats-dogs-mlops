import logging
import time
from fastapi import Request

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger("cats_dogs_api")

metrics = {
    "request_count": 0,
    "total_latency_ms": 0.0,
    "predicted_cats": 0,
    "predicted_dogs": 0
}


async def log_requests(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    latency_ms = (time.time() - start_time) * 1000

    metrics["request_count"] += 1
    metrics["total_latency_ms"] += latency_ms

    logger.info(f"{request.method} {request.url.path} - {response.status_code} - {latency_ms:.2f}ms")
    return response

