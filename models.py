"""Pydantic models for request/response schemas."""

from datetime import datetime
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


# ─────────────────────────────────────────────
# Enums
# ─────────────────────────────────────────────

class Category(str, Enum):
    BILLING        = "Billing & Payments"
    TECHNICAL      = "Technical Support"
    ACCOUNT        = "Account Management"
    BUG_REPORT     = "Bug Report"
    FEATURE_REQ    = "Feature Request"
    COMPLAINT      = "Complaint"
    GENERAL        = "General Inquiry"


class Priority(str, Enum):
    CRITICAL = "Critical"   # Data loss, outage, security
    HIGH     = "High"       # Blocking issue, angry customer
    MEDIUM   = "Medium"     # Normal issue, needs follow-up
    LOW      = "Low"        # Question, suggestion, compliment


class Sentiment(str, Enum):
    POSITIVE = "Positive"
    NEUTRAL  = "Neutral"
    NEGATIVE = "Negative"
    ANGRY    = "Angry"


# ─────────────────────────────────────────────
# Request models
# ─────────────────────────────────────────────

class ClassifyRequest(BaseModel):
    message: str = Field(..., min_length=5, max_length=5000,
                         description="Customer support message to classify")
    customer_id: Optional[str] = Field(None, description="Optional customer identifier")
    channel: Optional[str] = Field(None, description="e.g. email, chat, twitter")


class BatchClassifyRequest(BaseModel):
    messages: list[ClassifyRequest] = Field(..., min_length=1, max_length=50,
                                             description="Up to 50 messages to classify")


# ─────────────────────────────────────────────
# Response models
# ─────────────────────────────────────────────

class ClassificationResult(BaseModel):
    id: str
    message: str
    category: Category
    priority: Priority
    sentiment: Sentiment
    confidence: float = Field(..., ge=0.0, le=1.0)
    summary: str = Field(..., description="One-line summary of the issue")
    suggested_action: str = Field(..., description="Recommended next step for support agent")
    tags: list[str] = Field(default_factory=list, description="Relevant topic tags")
    customer_id: Optional[str] = None
    channel: Optional[str] = None
    classified_at: datetime = Field(default_factory=datetime.utcnow)


class BatchClassificationResult(BaseModel):
    results: list[ClassificationResult]
    total: int
    processing_time_ms: int


class StatsResponse(BaseModel):
    total_classified: int
    by_category: dict[str, int]
    by_priority: dict[str, int]
    by_sentiment: dict[str, int]
    avg_confidence: float


class HealthResponse(BaseModel):
    status: str
    model: str
    total_classified: int


# ─────────────────────────────────────────────
# Model switcher
# ─────────────────────────────────────────────

class ModelInfo(BaseModel):
    id: str                  # model identifier sent to the API
    name: str                # display name
    description: str         # short capability note
    speed: str               # "Fast" | "Balanced" | "Powerful"
    context_k: int           # context window in thousands of tokens
    is_active: bool = False  # currently selected


class SwitchModelRequest(BaseModel):
    model_id: str = Field(..., description="Model ID to switch to")


class SwitchModelResponse(BaseModel):
    previous: str
    current: str
    message: str
