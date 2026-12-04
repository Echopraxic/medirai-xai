"""HTTP service (FastAPI). Run: uvicorn medirai_xai.app:app --host 0.0.0.0 --port 8080

  POST /v1/predict    multipart: image=<file>, options=<JSON PredictOptions> (optional)
  POST /v1/feedback   JSON FeedbackRequest: per-reason agree/disagree, clinician decision
  POST /v1/outcome    JSON OutcomeRequest: histopathology result linked to a prediction or lesion
  GET  /v1/health     readiness (200 when the models are loaded, 503 while loading or on error)
  GET  /openapi.json  the machine-readable contract
No authentication here: MedirAI's gateway authenticates callers, and this service must not be exposed past it.
"""
import json
import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from . import CONTRACT_VERSION, SERVICE_VERSION
from .config import load_settings
from .pipeline import ImageError
from .schemas import Ack, FeedbackRequest, Health, OutcomeRequest, PredictOptions, PredictResponse

log = logging.getLogger("medirai_xai")


def error(status, code, message):
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def create_app(engine_factory=None, settings=None):
    settings = settings or load_settings()
    state = {"engine": None, "status": "loading", "detail": None}

    def load():
        try:
            if engine_factory:
                state["engine"] = engine_factory(settings)
            else:
                from .engine import Engine
                state["engine"] = Engine.from_settings(settings)
            state["status"] = "ok"
        except Exception as err:    # reported by /v1/health; requests get 503
            log.exception("model loading failed")
            state["status"], state["detail"] = "error", f"{type(err).__name__}: {err}"

    @asynccontextmanager
    async def lifespan(_app):
        threading.Thread(target=load, daemon=True).start()   # /v1/health answers 503 until loading finishes
        yield

    app = FastAPI(title="MedirAI explainable lesion assessment", version=CONTRACT_VERSION, lifespan=lifespan,
                  description="One photograph in; a decision, a checked explanation and review flags out. "
                              "Contract /v1 (additive changes only).")

    def engine():
        return state["engine"] if state["status"] == "ok" else None

    @app.get("/v1/health", response_model=Health)
    def health():
        e = engine()
        if e is None:
            body = {"status": state["status"], "contract_version": CONTRACT_VERSION,
                    "service_version": SERVICE_VERSION, "bundle_id": None, "device": None, "llm_chain": [],
                    "detail": state["detail"]}
            return JSONResponse(status_code=503, content=body)
        return e.health()

    @app.post("/v1/predict", response_model=PredictResponse,
              responses={400: {}, 413: {}, 415: {}, 422: {}, 503: {}})
    async def predict(request: Request, image: UploadFile = File(...), options: str | None = Form(None)):
        e = engine()
        if e is None:
            return error(503, "not_ready", f"models are {state['status']}")
        try:
            opts = PredictOptions(**json.loads(options)) if options else PredictOptions()
        except (json.JSONDecodeError, ValidationError, TypeError) as err:
            return error(422, "invalid_options", str(err)[:500])
        if image.content_type and not image.content_type.startswith("image/"):
            return error(415, "unsupported_media_type", "upload a JPEG or PNG photograph")
        raw = await image.read(settings.max_image_bytes + 1)
        if len(raw) > settings.max_image_bytes:
            return error(413, "image_too_large", f"limit is {settings.max_image_bytes} bytes")
        try:
            return await run_in_threadpool(e.predict, raw, opts)   # keeps /v1/health answering meanwhile
        except ImageError as err:
            return error(400, "invalid_image", str(err))
        except ValueError as err:   # e.g. a reference given without the salt configured
            return error(400, "invalid_request", str(err))

    @app.post("/v1/feedback", response_model=Ack)
    def feedback(body: FeedbackRequest):
        e = engine()
        if e is None:
            return error(503, "not_ready", f"models are {state['status']}")
        try:
            return {"ok": True, "linked_predictions": e.store.save_feedback(body.model_dump(mode="json"))}
        except KeyError:
            return error(404, "unknown_request_id", "no prediction with this request_id")

    @app.post("/v1/outcome", response_model=Ack)
    def outcome(body: OutcomeRequest):
        e = engine()
        if e is None:
            return error(503, "not_ready", f"models are {state['status']}")
        try:
            return {"ok": True, "linked_predictions": e.store.save_outcome(body.model_dump(mode="json"))}
        except KeyError as err:
            return error(404, "not_found", f"no prediction matches {err}")
        except ValueError as err:
            return error(400, "invalid_request", str(err))

    app.state.service = state
    return app


app = create_app()   # models load in a background thread at startup, not on import
