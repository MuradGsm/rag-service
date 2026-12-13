# RAG Support Service

A customer-support assistant for a project-management SaaS product. It answers user questions **strictly from the official documentation** using Retrieval-Augmented Generation (RAG): documents are split into chunks, embedded, stored in PostgreSQL with pgvector, and retrieved by semantic similarity at question time.

## Features

- **Vector search** over documentation chunks (pgvector, cosine distance) with a relevance threshold, so off-topic questions get a polite "not found" answer instead of a hallucination.
- **Grounded answers**: the LLM only sees retrieved fragments and a strict system prompt (no outside knowledge, no leaking instructions, prompt-injection resistant).
- **Structured responses**: answer text, `found` flag, `source_ids` of the fragments used, and a `needs_human_support` flag.
- **Streaming endpoint** (Server-Sent Events) for token-by-token output.
- **Agent and workflow variants** (LangChain agent / LangGraph graph) that route questions between the knowledge base and billing tools, and can create support tickets.
- **OpenAI-compatible providers**: configured for NVIDIA's `integrate.api.nvidia.com`, but any OpenAI-compatible endpoint works.

## Tech stack

- Python 3.12+ (tested on 3.14)
- FastAPI + Uvicorn
- SQLAlchemy 2.0 + Alembic
- PostgreSQL + pgvector
- LangChain, LangGraph, `langchain-text-splitters`
- `openai` SDK (embeddings), `langchain-openai` (chat)
- Pydantic Settings

## Project structure

```
rag-servis/
├── app/
│   ├── api/            # FastAPI routers (/ask, /ask/stream)
│   ├── ai/             # LLM factory, embeddings, prompts, agent
│   ├── services/       # chat, knowledge (retrieval), billing, workflow
│   ├── repositories/   # DB access: chunks, support tickets
│   ├── db/             # SQLAlchemy models and session
│   ├── schemas/        # Pydantic request/response models
│   ├── config.py       # Settings loaded from .env
│   └── main.py         # FastAPI application
├── scripts/
│   └── index_documents.py   # Chunk, embed and store documentation
├── data/docs/          # Markdown documentation to index
├── alembic/            # Database migrations
├── docker-compose.yml
└── requirements.txt
```

## How it works

```
 question ──► embed (query) ──► pgvector cosine search ──► filter by max_distance
                                                              │
                                   ┌──────────────────────────┘
                                   ▼
                       context empty? ── yes ──► "not found" answer
                                   │ no
                                   ▼
                 LLM (system prompt + <context> + question)
                                   ▼
                       answer + found + source_ids
```

Indexing is the offline half: `data/docs/**/*.md` → split into chunks (~1000 characters, 100 overlap) → embedded as `passage` → stored in the `chunk` table.

## Getting started

### 1. Prerequisites

- Python 3.12+
- PostgreSQL with the `vector` extension (the included `docker-compose.yml` can provide the database)
- API keys for an OpenAI-compatible provider (e.g. NVIDIA Build)

### 2. Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure

Create a `.env` file in the project root:

```env
LLM_API_KEY=your-chat-model-key
EMBED_MODEL_KEY=your-embedding-model-key
DATABASE_URL=postgresql+psycopg://user:password@localhost:5432/ragdb

# Optional (defaults shown in app/config.py)
CHAT_MODEL=nvidia/nemotron-3-ultra-550b-a55b
EMBEDDING_MODEL=nvidia/nemotron-3.5-embed-8b
EMBBEDING_DEMENSION=768
MAX_DISTANCE=0.7
```

Notes:

- `DATABASE_URL` must use the `postgresql+psycopg://` prefix for the psycopg v3 driver.
- `EMBBEDING_DEMENSION` must match the model's supported output size and the `Vector(N)` column in the database. If you change it, recreate the table and re-index.
- `MAX_DISTANCE` is the cosine-distance cutoff (0 = identical, 2 = opposite). `0.7` is a reasonable start; tune it on your own questions.

### 4. Set up the database

```bash
docker compose up -d                       # start PostgreSQL (if using the compose file)
psql "$DATABASE_URL" -c "CREATE EXTENSION IF NOT EXISTS vector;"
alembic upgrade head
```

### 5. Index the documentation

Put Markdown files into `data/docs/` (subfolders are supported), then run from the project root:

```bash
python -m scripts.index_documents
```

The script clears the `chunk` table before inserting, so it is safe to re-run after editing the docs.

### 6. Run the API

```bash
uvicorn app.main:app --reload
```

Interactive docs: <http://127.0.0.1:8000/docs>

## API

### `POST /ask`

```json
{ "question": "How do I invite a teammate to a project?" }
```

Response:

```json
{
  "answer": "...",
  "found": true,
  "source_ids": [3, 7],
  "needs_human_support": false
}
```

If nothing relevant is found, the service returns a fixed "not found" message with `found: false` and `needs_human_support: true`, without calling the LLM.

### `POST /ask/stream`

Same request body. The response is a `text/event-stream`:

```
data: {"type": "token", "text": "To invite "}
data: {"type": "token", "text": "a teammate..."}
data: {"type": "done", "found": true, "source_ids": [3, 7], "needs_human_support": false}
```

On a provider failure mid-stream the server sends `{"type": "error", "message": "..."}`.

```bash
curl -N -X POST http://127.0.0.1:8000/ask/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I reset my password?"}'
```

In streaming mode `source_ids` come from retrieval, and `found` means "retrieval returned context", not "the model confirmed the answer".

## Tuning retrieval quality

1. Temporarily print the distances returned by `search_chunks` for a handful of in-scope and out-of-scope questions.
2. Set `MAX_DISTANCE` between the worst in-scope result and the best out-of-scope result.
3. If relevant questions score poorly, experiment with `chunk_size` / `chunk_overlap` in `scripts/index_documents.py` and re-index.
4. If exact terms (error codes, plan names) are missed, consider adding hybrid search (Postgres full-text search + RRF).

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `422 input rejected by content safety screening` | The provider's moderation rejected the text; handle `openai.UnprocessableEntityError` or rephrase. |
| `ModuleNotFoundError: app` when running the script | Run it from the project root with `python -m scripts.index_documents` (no `.py`). |
| `different vector dimensions` on insert/search | `EMBBEDING_DEMENSION` differs from the table's `Vector(N)`; recreate the table and re-index. |
| Every question returns "not found" | Table is empty, documents were indexed with the wrong input type, or `MAX_DISTANCE` is too low. |
| `Function must have a docstring` | A `@tool` function in `app/ai/agent.py` needs a docstring or `description=`. |

## Security notes

- Never commit `.env`; keep API keys out of the repository.
- Retrieved text and user questions are treated as data, not instructions (see the system prompt).
- Do not let the model choose account identifiers for billing tools in production; derive them from the authenticated user.

## License

Add your license here.