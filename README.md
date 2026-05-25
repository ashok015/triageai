# 🎯 Customer Support AI Classifier

AI-powered system that classifies customer support messages into **categories**, **priorities**, and **sentiments** using OpenAI — with a FastAPI backend and a real-time web dashboard.

## Features

| Feature | Details |
|---------|---------|
| 📁 **7 Categories** | Billing, Technical, Account, Bug Report, Feature Request, Complaint, General Inquiry |
| 🚦 **4 Priority Levels** | Critical · High · Medium · Low |
| 😊 **Sentiment Analysis** | Positive · Neutral · Negative · Angry |
| 💡 **Suggested Actions** | Specific next-step recommendations per ticket |
| 🏷️ **Auto-tagging** | 1–4 topic tags per message |
| 📊 **Dashboard UI** | Classify, batch, history, and stats in the browser |
| ⚡ **Batch API** | Up to 50 messages classified concurrently |

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set your OpenAI API key
cp .env.example .env
# Edit .env and add your key: OPENAI_API_KEY=sk-...

# 3. Run
uvicorn main:app --reload

# 4. Open the dashboard
open http://localhost:8000
```

## API Endpoints

### `POST /classify`
Classify a single message.

```json
{
  "message": "I've been charged twice this month!",
  "customer_id": "cust_123",   // optional
  "channel": "email"           // optional
}
```

**Response:**
```json
{
  "id": "uuid",
  "category": "Billing & Payments",
  "priority": "High",
  "sentiment": "Negative",
  "confidence": 0.95,
  "summary": "Customer reports duplicate charge on subscription",
  "suggested_action": "Pull billing records for this customer, confirm duplicate, and issue refund within 24h",
  "tags": ["duplicate-charge", "billing", "refund"]
}
```

### `POST /classify/batch`
Classify up to 50 messages concurrently.

```json
{
  "messages": [
    { "message": "Can't log in since yesterday" },
    { "message": "Please add dark mode" }
  ]
}
```

### `GET /history?limit=50`
Returns the most recent classification results (newest first).

### `GET /stats`
Aggregated counts by category, priority, sentiment + average confidence.

### `DELETE /history`
Clear the in-memory history.

### `GET /health`
Liveness check — returns model name and total count.

## Interactive API Docs

FastAPI auto-generates Swagger UI at **http://localhost:8000/docs**

## Architecture

```
static/index.html    ← Single-page web dashboard
main.py              ← FastAPI app, routes, in-memory history
classifier.py        ← OpenAI integration, prompt, JSON parsing
models.py            ← Pydantic schemas (enums, request/response)
```

## Customization

### Change categories or priority rules
Edit the `SYSTEM_PROMPT` in [classifier.py](classifier.py).

### Swap to GPT-4o for higher accuracy
In `.env`:
```
OPENAI_MODEL=gpt-4o
```

### Persist to a database
Replace the `deque` in `main.py` with SQLAlchemy + PostgreSQL/SQLite.

## Cost

Using `gpt-4o-mini` (default): ~**$0.0002 per classification** (400 tokens in + out).  
At 10,000 messages/day that's ~**$2/day**.
"# triageai" 
