from fastapi import FastAPI, UploadFile, File, HTTPException
from app.inference import predict_image
from app.schema import PredictionResponse
from app.logger import log_requests, metrics

app = FastAPI(title="Cats vs Dogs Classifier API")
app.middleware("http")(log_requests)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def get_metrics():
    avg_latency = (
        metrics["total_latency_ms"] / metrics["request_count"]
        if metrics["request_count"] > 0 else 0.0
    )

    return {
        "request_count": metrics["request_count"],
        "avg_latency_ms": round(avg_latency, 2),
        "predicted_cats": metrics["predicted_cats"],
        "predicted_dogs": metrics["predicted_dogs"]
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    image_bytes = await file.read()
    result = predict_image(image_bytes)

    if result["label"] == "cat":
        metrics["predicted_cats"] += 1
    else:
        metrics["predicted_dogs"] += 1

    return result

