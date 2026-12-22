"""FastAPI backend that also serves the web page. Run from the project root:

    python -m uvicorn api.app:app

then open http://127.0.0.1:8000 for the web page, or http://127.0.0.1:8000/docs to test the API.
"""
from contextlib import asynccontextmanager
from enum import Enum
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from api.inference import MODEL_NAMES, QUANTIZED, Classifier

MAX_FILE_MB = 10
STATIC_DIR = Path(__file__).resolve().parent / "static"
WEB_DIR = Path(__file__).resolve().parent.parent / "frontend" / "web"
ModelName = Enum("ModelName", {name: name for name in [*MODEL_NAMES, QUANTIZED]}, type=str)


class Prediction(BaseModel):
    label: str
    confidence: float
    recycling_bin: str


class PredictionResponse(BaseModel):
    model: str
    title: str
    inference_time_ms: float
    model_size_mb: float
    top3: list[Prediction]
    gradcam_base64: str | None = None
    gradcam_ms: float | None = None


class ModelInfo(BaseModel):
    id: str
    title: str
    size_mb: float
    gradcam: bool
    test_accuracy: float | None = None
    test_macro_f1: float | None = None


class Health(BaseModel):
    status: str
    models_loaded: list[str]
    models: list[ModelInfo]
    classes: list[str]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.classifier = Classifier()  # every model is loaded once, here, not on each request
    app.state.classifier.warm_up()
    yield


app = FastAPI(title="Waste and Recycling Classification API", version="2.0.0", lifespan=lifespan,
              docs_url=None,  # /docs is defined below, with Swagger UI served from api/static
              description="Upload a photo of a waste item and get the three most likely classes, "
                          "the recycling bin, and optionally a Grad-CAM heat map.")

# Lets the web page call the API when it is opened as a local file or from another local port.
app.add_middleware(CORSMiddleware, allow_origin_regex=r"(null|https?://(localhost|127\.0\.0\.1)(:\d+)?)",
                   allow_methods=["GET", "POST"], allow_headers=["*"])


@app.get("/health", response_model=Health, summary="Is the service ready, and which models are loaded?")
def health(request: Request):
    classifier = request.app.state.classifier
    return {"status": "ok" if classifier.models else "no models found in models/",
            "models_loaded": list(classifier.models), "models": classifier.info(),
            "classes": classifier.class_names}


@app.post("/predict", response_model=PredictionResponse, summary="Classify one image",
          responses={400: {"description": "Empty or unreadable image"}, 413: {"description": "File too large"},
                     503: {"description": "The chosen model is not available"}})
def predict(request: Request,
            file: UploadFile = File(description="A photo of one waste item (JPG, PNG, WebP or BMP)"),
            model: ModelName = Form(description="Which model to use"),
            gradcam: bool = Form(False, description="Also return a Grad-CAM heat map (PyTorch models only)")):
    classifier = request.app.state.classifier
    if model.value not in classifier.models:
        raise HTTPException(503, f"Model '{model.value}' is not available. Loaded models: {list(classifier.models)}")
    data = file.file.read(MAX_FILE_MB * 1_000_000 + 1)
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")
    if len(data) > MAX_FILE_MB * 1_000_000:
        raise HTTPException(413, f"The file is larger than {MAX_FILE_MB} MB.")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "The file is not a readable image. Please upload a JPG, PNG, WebP or BMP file.")
    return classifier.predict(image, model.value, gradcam=gradcam)


@app.get("/docs", include_in_schema=False)
def swagger_ui():
    # Swagger UI 5.36.0 is kept in api/static/swagger-ui, so /docs works without internet.
    return get_swagger_ui_html(openapi_url=app.openapi_url, title=f"{app.title} - Swagger UI",
                               swagger_js_url="/static/swagger-ui/swagger-ui-bundle.js",
                               swagger_css_url="/static/swagger-ui/swagger-ui.css",
                               swagger_favicon_url="/static/favicon.svg")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# The web page. Mounted last, so that /health, /predict and /docs keep working.
if WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
