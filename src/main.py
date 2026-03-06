from contextlib import asynccontextmanager
from fastapi import FastAPI
from api.http_routes import router
from config.settings import DEVICE
from api.dependencies import get_detector, get_segmenter, get_tracker, \
                             get_detect_use_case, get_detect_segment_use_case, \
                             get_tracking_use_case


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Starting to load the models...", flush=True)
    detector = get_detector()
    segmenter = get_segmenter()
    tracker = get_tracker()
    print("Models are loaded!", flush=True)
    detect_use_case = get_detect_use_case()
    detect_segment_use_case = get_detect_segment_use_case()
    tracking_use_case = get_tracking_use_case()
    print("Use cases are loaded!", flush=True)
    yield


app = FastAPI(lifespan=lifespan)
app.include_router(router)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "device": DEVICE,
        "model_loaded": True
    }

