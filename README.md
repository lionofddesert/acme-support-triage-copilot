# AcmeDesk Support Triage + Resolution Copilot

A production-ready system that automatically triages customer support tickets and generates grounded draft responses using traditional ML and RAG.

## Architecture

```
Ticket (subject + body)
        │
        ▼
┌──────────────────┐
│  ML Triage Model │  TF-IDF + LogisticRegression
│  (category +     │  → category (9-class)
│   priority)      │  → priority (P0/P1/P2)
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  RAG Retriever   │  Category-filtered ChromaDB search
│  (KB docs)       │  OpenAI embeddings
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  LLM Generator   │  Priority-adjusted prompts
│  (OpenAI)        │  Structured JSON output
└────────┬─────────┘
         │
         ▼
  Response: draft_reply + internal_next_steps + citations
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for detailed design and tradeoffs.
See [reports/model_selection.md](reports/model_selection.md) for the ML model selection rationale (LinearSVC vs LogisticRegression).

## Quick Start

### Prerequisites

- Python 3.10+
- OpenAI API key

### Setup

```bash
# Clone and install
pip install -e ".[dev]"

# Configure environment
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### Train ML Model

```bash
python -m scripts.train
```

Outputs:
- `artifacts/` — trained model files
- `reports/ml_metrics.json` — evaluation metrics

### Generate Test Predictions

```bash
python -m scripts.predict
```

Outputs: `reports/test_predictions.csv`

### Ingest Knowledge Base

```bash
python -m scripts.ingest_kb
```

Outputs: `artifacts/chroma_db/` — vector store

### Run RAG Evaluation

```bash
python -m scripts.eval_rag
```

Outputs: `reports/rag_eval.md`

### Run Tests

```bash
pytest tests/ -v
```

### Start API Server

```bash
uvicorn src.api.app:app --reload
```

Or with Docker:

```bash
docker compose up --build
```

## API Endpoints

### `GET /health`

Returns service status.

### `POST /triage`

```json
{
  "subject": "Payment failed",
  "body": "I was charged twice for my subscription"
}
```

Returns: `{ category, priority, confidence: { category, priority } }`

### `POST /answer`

```json
{
  "subject": "Payment failed",
  "body": "I was charged twice for my subscription",
  "user_question": "Can I get a refund?"
}
```

Returns: `{ triage, draft_reply, internal_next_steps, citations }`

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | (required) | OpenAI API key |
| `LLM_MODEL` | `gpt-4o` | LLM model for generation |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `ARTIFACTS_DIR` | `artifacts` | Path to model artifacts |
| `DATA_DIR` | `data` | Path to dataset |
| `CHROMA_PERSIST_DIR` | `artifacts/chroma_db` | ChromaDB storage path |
| `LOG_LEVEL` | `INFO` | Logging level |

## Project Structure

```
src/
├── config.py          # Environment-based configuration
├── ml/
│   ├── train.py       # Training pipeline (TF-IDF + LogisticRegression)
│   ├── model.py       # Inference wrapper
│   └── predict.py     # Test set predictions
├── rag/
│   ├── ingest.py      # KB ingestion into ChromaDB
│   ├── retriever.py   # Category-filtered retrieval
│   ├── prompts.py     # Priority-adjusted prompt templates
│   └── generator.py   # OpenAI response generation
├── pipeline.py        # Combined triage + RAG integration
└── api/
    ├── app.py         # FastAPI application
    ├── routes.py      # Endpoint definitions
    └── schemas.py     # Request/response models
```
