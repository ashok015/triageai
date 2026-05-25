"""Groq-powered customer support message classifier (OpenAI-compatible API)."""

import json
import uuid
import logging
from datetime import datetime

from openai import AsyncOpenAI

from models import (
    Category, Priority, Sentiment,
    ClassifyRequest, ClassificationResult,
)

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# System prompt
# ─────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert customer support triage specialist. Analyze the customer
message provided and return a JSON object with the following fields:

{
  "category": one of [
    "Billing & Payments",
    "Technical Support",
    "Account Management",
    "Bug Report",
    "Feature Request",
    "Complaint",
    "General Inquiry"
  ],
  "priority": one of ["Critical", "High", "Medium", "Low"] where:
    - Critical = data loss, security breach, service outage, extreme urgency
    - High     = blocking issue, very frustrated customer, time-sensitive
    - Medium   = non-blocking issue, normal request
    - Low      = general question, suggestion, compliment, low urgency
  "sentiment": one of ["Positive", "Neutral", "Negative", "Angry"],
  "confidence": float 0.0–1.0 reflecting your certainty,
  "summary": a single concise sentence describing the customer's core issue,
  "suggested_action": specific recommended next step for a support agent,
  "tags": array of 1–4 short relevant tags (e.g. ["password-reset", "login"])
}

Rules:
- Always output valid JSON, nothing else.
- Prioritize customer safety and data integrity when assigning Critical priority.
- Be specific in suggested_action — avoid generic phrases like "look into it".
- Tags should be lowercase, hyphenated, concise."""


# ─────────────────────────────────────────────
# Classifier class
# ─────────────────────────────────────────────

GROQ_BASE_URL = "https://api.groq.com/openai/v1"


class SupportClassifier:
    def __init__(self, api_key: str, model: str = "llama-3.3-70b-versatile",
                 base_url: str | None = None):
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url or GROQ_BASE_URL,
        )
        self.model = model

    async def classify(self, request: ClassifyRequest) -> ClassificationResult:
        """Classify a single support message."""
        user_content = f"Customer message:\n\"\"\"\n{request.message}\n\"\"\""
        if request.channel:
            user_content += f"\n\nChannel: {request.channel}"

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": user_content},
                ],
                temperature=0.1,   # Low temperature for consistent classification
                max_tokens=400,
            )

            raw = response.choices[0].message.content
            data = json.loads(raw)

            return ClassificationResult(
                id=str(uuid.uuid4()),
                message=request.message,
                category=Category(data["category"]),
                priority=Priority(data["priority"]),
                sentiment=Sentiment(data["sentiment"]),
                confidence=float(data.get("confidence", 0.85)),
                summary=data["summary"],
                suggested_action=data["suggested_action"],
                tags=data.get("tags", []),
                customer_id=request.customer_id,
                channel=request.channel,
                classified_at=datetime.utcnow(),
            )

        except json.JSONDecodeError as e:
            logger.error("OpenAI returned invalid JSON: %s", e)
            raise ValueError(f"Classification failed: invalid JSON from model — {e}") from e
        except Exception as e:
            logger.error("OpenAI API error: %s", e)
            raise

    async def classify_batch(
        self, requests: list[ClassifyRequest]
    ) -> list[ClassificationResult]:
        """Classify multiple messages concurrently."""
        import asyncio
        tasks = [self.classify(req) for req in requests]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        output = []
        for req, result in zip(requests, results):
            if isinstance(result, Exception):
                logger.error("Batch item failed for message '%s…': %s",
                             req.message[:40], result)
                # Return a fallback result so the batch doesn't fail entirely
                output.append(ClassificationResult(
                    id=str(uuid.uuid4()),
                    message=req.message,
                    category=Category.GENERAL,
                    priority=Priority.MEDIUM,
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.0,
                    summary="Classification failed — manual review required",
                    suggested_action="Review manually; classification error occurred",
                    tags=["error"],
                    customer_id=req.customer_id,
                    channel=req.channel,
                ))
            else:
                output.append(result)

        return output
