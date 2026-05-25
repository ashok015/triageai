"""
Customer Support AI Classifier
FastAPI backend — classify, batch, history, stats
"""

import os
import time
import logging
from collections import Counter, deque
from contextlib import asynccontextmanager
from typing import Annotated

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from models import (
    ClassifyRequest, ClassificationResult,
    BatchClassifyRequest, BatchClassificationResult,
    StatsResponse, HealthResponse,
    ModelInfo, SwitchModelRequest, SwitchModelResponse,
)
from classifier import SupportClassifier

# ─────────────────────────────────────────────
# Available models catalogue
# ─────────────────────────────────────────────

AVAILABLE_MODELS: list[ModelInfo] = [
    ModelInfo(
        id="llama-3.3-70b-versatile",
        name="Llama 3.3 70B",
        description="Best accuracy — ideal for nuanced support triage",
        speed="Balanced",
        context_k=128,
    ),
    ModelInfo(
        id="llama-3.1-8b-instant",
        name="Llama 3.1 8B Instant",
        description="Fastest responses — great for high-volume batch work",
        speed="Fast",
        context_k=128,
    ),
    ModelInfo(
        id="gemma2-9b-it",
        name="Gemma 2 9B",
        description="Google's instruction-tuned model — strong reasoning",
        speed="Fast",
        context_k=8,
    ),
    ModelInfo(
        id="llama-3.1-70b-versatile",
        name="Llama 3.1 70B",
        description="Previous-gen 70B — reliable fallback",
        speed="Balanced",
        context_k=128,
    ),
]

# ─────────────────────────────────────────────
# Bootstrap
# ─────────────────────────────────────────────

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(name)s  %(message)s")
logger = logging.getLogger("support-classifier")

# In-memory history (last 500 results; swap for a DB in production)
_history: deque[ClassificationResult] = deque(maxlen=500)
_classifier: SupportClassifier | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _classifier
    # Support both Groq (default) and OpenAI keys
    api_key  = os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("LLM_BASE_URL")   # leave blank to use Groq default
    if not api_key:
        raise RuntimeError(
            "No API key found — set GROQ_API_KEY (free at console.groq.com) "
            "or OPENAI_API_KEY in .env"
        )
    model = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
    _classifier = SupportClassifier(api_key=api_key, model=model, base_url=base_url)
    provider = "Groq" if os.getenv("GROQ_API_KEY") else "OpenAI"
    logger.info("✅  Classifier ready  (provider=%s  model=%s)", provider, model)
    yield
    logger.info("Shutting down...")


# ─────────────────────────────────────────────
# App
# ─────────────────────────────────────────────

app = FastAPI(
    title="Customer Support AI Classifier",
    description="Classify support messages into categories, priority, and sentiment using OpenAI.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve the web UI
app.mount("/static", StaticFiles(directory="static"), name="static")


# ─────────────────────────────────────────────
# Dependency
# ─────────────────────────────────────────────

def get_classifier() -> SupportClassifier:
    if _classifier is None:
        raise HTTPException(status_code=503, detail="Classifier not initialised")
    return _classifier


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def serve_ui():
    return FileResponse("static/index.html")


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health(clf: Annotated[SupportClassifier, Depends(get_classifier)]):
    """Liveness check."""
    return HealthResponse(
        status="ok",
        model=clf.model,
        total_classified=len(_history),
    )


@app.post(
    "/classify",
    response_model=ClassificationResult,
    status_code=status.HTTP_200_OK,
    tags=["Classification"],
    summary="Classify a single support message",
)
async def classify_message(
    req: ClassifyRequest,
    clf: Annotated[SupportClassifier, Depends(get_classifier)],
):
    """
    Analyze one customer support message and return:
    - **category** — type of request
    - **priority** — Critical / High / Medium / Low
    - **sentiment** — customer's emotional tone
    - **confidence** — model certainty 0–1
    - **summary** — one-line issue description
    - **suggested_action** — recommended next step
    - **tags** — topic labels
    """
    try:
        result = await clf.classify(req)
        _history.appendleft(result)
        return result
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.exception("Unhandled error during classification")
        raise HTTPException(status_code=500, detail=str(e))


@app.post(
    "/classify/batch",
    response_model=BatchClassificationResult,
    tags=["Classification"],
    summary="Classify up to 50 messages at once",
)
async def classify_batch(
    req: BatchClassifyRequest,
    clf: Annotated[SupportClassifier, Depends(get_classifier)],
):
    """
    Classify multiple messages concurrently. Returns results in the same order
    as the input. Failed individual items are returned with `confidence: 0.0`
    and `tags: ["error"]` rather than failing the whole batch.
    """
    start = time.monotonic()
    results = await clf.classify_batch(req.messages)
    elapsed_ms = int((time.monotonic() - start) * 1000)

    for r in results:
        _history.appendleft(r)

    return BatchClassificationResult(
        results=results,
        total=len(results),
        processing_time_ms=elapsed_ms,
    )


@app.get(
    "/history",
    response_model=list[ClassificationResult],
    tags=["Data"],
    summary="Recent classification results (newest first, max 500)",
)
async def get_history(limit: int = 50):
    """Return the most recent classification results (capped at 500 in memory)."""
    limit = min(limit, 500)
    return list(_history)[:limit]


@app.get(
    "/stats",
    response_model=StatsResponse,
    tags=["Data"],
    summary="Aggregated statistics over all classified messages",
)
async def get_stats():
    """Return counts by category, priority, and sentiment, plus average confidence."""
    if not _history:
        return StatsResponse(
            total_classified=0,
            by_category={},
            by_priority={},
            by_sentiment={},
            avg_confidence=0.0,
        )

    cat_counter  = Counter(r.category.value   for r in _history)
    pri_counter  = Counter(r.priority.value   for r in _history)
    sent_counter = Counter(r.sentiment.value  for r in _history)
    avg_conf     = sum(r.confidence for r in _history) / len(_history)

    return StatsResponse(
        total_classified=len(_history),
        by_category=dict(cat_counter),
        by_priority=dict(pri_counter),
        by_sentiment=dict(sent_counter),
        avg_confidence=round(avg_conf, 3),
    )


@app.delete("/history", tags=["Data"], summary="Clear classification history")
async def clear_history():
    """Wipe the in-memory history (useful for testing)."""
    _history.clear()
    return {"message": "History cleared"}


# ─────────────────────────────────────────────
# Model switcher
# ─────────────────────────────────────────────

@app.get(
    "/models",
    response_model=list[ModelInfo],
    tags=["System"],
    summary="List available models",
)
async def list_models(clf: Annotated[SupportClassifier, Depends(get_classifier)]):
    """Return all available models, marking the currently active one."""
    return [
        m.model_copy(update={"is_active": m.id == clf.model})
        for m in AVAILABLE_MODELS
    ]


@app.put(
    "/model",
    response_model=SwitchModelResponse,
    tags=["System"],
    summary="Switch the active model",
)
async def switch_model(
    req: SwitchModelRequest,
    clf: Annotated[SupportClassifier, Depends(get_classifier)],
):
    """Hot-swap the model used for classification — no restart needed."""
    valid_ids = {m.id for m in AVAILABLE_MODELS}
    if req.model_id not in valid_ids:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model '{req.model_id}'. Valid options: {sorted(valid_ids)}",
        )
    previous = clf.model
    if previous == req.model_id:
        return SwitchModelResponse(
            previous=previous,
            current=clf.model,
            message="Already using this model — no change made.",
        )
    clf.model = req.model_id
    logger.info("Model switched: %s → %s", previous, req.model_id)
    return SwitchModelResponse(
        previous=previous,
        current=clf.model,
        message=f"Switched from {previous} to {req.model_id}",
    )
