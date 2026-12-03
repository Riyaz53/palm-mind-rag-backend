# Document RAG API

A FastAPI backend with two REST APIs:

1. **Document Ingestion API**: upload a `.pdf` or `.txt` file. It extracts the text and splits it into chunks with one of two chunking strategies. It then creates embeddings with Gemini, stores them in **Qdrant**, and saves the file's metadata in **PostgreSQL**.
2. **Conversational RAG API**: ask questions about the uploaded documents in a multi-turn chat. The chat history lives in **Redis**. The assistant can also **book an interview** (name, email, date, time) through LLM function calling, and the bookings are saved in PostgreSQL.

The RAG pipeline is written by hand. It uses no LangChain, no `RetrievalQAChain`, no FAISS or Chroma, and has no UI.

## Tech stack

| Part | Choice |
|---|---|
| API | FastAPI, Pydantic v2 |
| LLM + embeddings | Google Gemini (`google-genai` SDK) |
| Vector database | Qdrant |
| Metadata + bookings | PostgreSQL, SQLAlchemy 2.0, Alembic |
| Chat memory | Redis |
| Quality | pytest (52 tests), mypy `--strict`, ruff, GitHub Actions |

## Quick start (Docker)

```bash
cp .env.example .env          # then put your Gemini key in GEMINI_API_KEY
docker compose up -d --build
```

- API docs (Swagger): http://localhost:8000/docs
- Health check: http://localhost:8000/health

A free Gemini key is available at https://aistudio.google.com/apikey.

## Run locally without Docker for the API

```bash
docker compose up -d db redis qdrant      # only the databases
python -m venv venv
venv\Scripts\activate                     # Windows (Linux/macOS: source venv/bin/activate)
pip install -r requirements-dev.txt
alembic upgrade head
uvicorn app.main:app --reload
```

## Tests and checks

The tests need no API key and no running services. Gemini is replaced by fakes, Qdrant runs in its in-memory mode, Redis by fakeredis, and PostgreSQL by SQLite.

```bash
pytest -q
mypy app tests
ruff check .
```

## API

### Documents

| Method | Path | What it does |
|---|---|---|
| POST | `/documents` | Upload and ingest a file (multipart form) |
| GET | `/documents` | List uploaded documents (metadata) |
| GET | `/documents/{id}` | One document's metadata |
| DELETE | `/documents/{id}` | Delete the document and all of its vectors |

Upload form fields:

| Field | Default | Notes |
|---|---|---|
| `file` | required | `.pdf` or `.txt`, max 10 MB |
| `chunking_strategy` | `fixed` | `fixed` or `sentence` |
| `chunk_size` | `1000` | characters, 100–8000 |
| `chunk_overlap` | `200` | characters, must be smaller than `chunk_size` |

```bash
curl -X POST http://localhost:8000/documents \
  -F "file=@handbook.pdf" -F "chunking_strategy=sentence" -F "chunk_size=800" -F "chunk_overlap=100"
```

### Chat

| Method | Path | What it does |
|---|---|---|
| POST | `/chat` | Send a message; returns the answer, its sources and any booking made |
| GET | `/chat/{session_id}/history` | The remembered conversation |
| DELETE | `/chat/{session_id}` | Forget the conversation |

```bash
curl -X POST http://localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"message": "How many days of paid leave do employees get?"}'
# -> {"session_id": "3f2c...", "answer": "...", "sources": [...], "booking": null}

curl -X POST http://localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"session_id": "3f2c...", "message": "And can I carry them over?"}'
```

A booking conversation looks like this:

```
user: I'd like to book an interview
bot:  Sure! What's your full name, email, and preferred date and time?
user: Riyaz Katwal, riyaz@example.com, next Monday at 3pm
bot:  Riyaz Katwal, riyaz@example.com, Monday 2026-12-07 at 15:00. Shall I book it?
user: yes
bot:  Your interview is booked, Riyaz Katwal. Date: Monday, 07 December 2026, time: 15:00 ...
      (the response also contains "booking": {...})
```

### Bookings

| Method | Path | What it does |
|---|---|---|
| GET | `/bookings` | All bookings, soonest first |
| GET | `/bookings/{id}` | One booking |

## How it works

### Ingestion

```
file ─► extract text (pypdf / UTF-8) ─► clean whitespace ─► chunk (fixed | sentence)
     ─► Gemini embeddings (batches of 100, task type RETRIEVAL_DOCUMENT, 768 dims)
     ─► Qdrant (vector + payload: document_id, filename, chunk_index, text)
     ─► PostgreSQL `documents` row (filename, size, strategy, chunk count, ...)
```

The vectors are written first and the database row is committed last. If the commit fails, the vectors are deleted again, so Qdrant never holds chunks from a document the database doesn't know about.

### The two chunking strategies

- **fixed**: windows of `chunk_size` characters, where each window starts `chunk_overlap` characters before the previous one ended. The end of a window moves back to the nearest space, so words aren't cut in half. It is predictable, but it can split sentences.
- **sentence**: splits the text into sentences, then packs whole sentences into each chunk up to `chunk_size`. The overlap is the last sentences of the previous chunk, up to `chunk_overlap` characters. Chunks read cleanly, but their sizes vary. A single sentence longer than `chunk_size` falls back to fixed splitting.

### Chat (custom RAG)

```
message ─► history from Redis
        ─► (follow-up?) LLM rewrites it as a standalone search query
        ─► embed query (RETRIEVAL_QUERY) ─► Qdrant top-k chunks
        ─► LLM(system prompt with rules + chunks + current date, history + message, tool: book_interview)
        ─► text answer, or tool call ─► validate (Pydantic) ─► save booking ─► confirmation
        ─► save user message + answer to Redis (last 20 messages, 24 h TTL)
```

**Multi-turn:** the full recent history is sent to the LLM. Before searching, a follow-up such as *"what about the second one?"* is rewritten into a standalone query, because the vector search can't see the conversation.

**Booking:** the LLM is given a `book_interview(name, email, date, time)` function. It asks for any missing details over several turns and resolves "next Monday" using the current date in the prompt. It confirms the details with the user, and only then calls the function. The LLM never writes to the database. Our code validates the arguments (email format, real date and time, not in the past, no duplicate) and saves the booking. A database unique constraint backs up the duplicate check. The confirmation message is written by our code, so it always shows exactly what was saved.

## Project structure

```
app/
  main.py                 app, routers, error handlers
  dependencies.py         dependency injection (real clients here, fakes in tests)
  core/                   settings, database, errors, logging
  models/                 SQLAlchemy tables: Document, Booking
  schemas/                Pydantic request/response models
  routers/                thin HTTP layer: documents, chat, bookings, health
  services/               business logic: extraction, chunking, ingestion, chat (RAG), booking, prompts
  integrations/           external systems behind Protocol interfaces: Gemini, Qdrant, Redis
alembic/                  database migrations
tests/                    pytest suite + fakes
```

Each external system sits behind a small `typing.Protocol` (`Embedder`, `ChatModel`, `VectorStore`, `ChatMemory`). The services depend on these interfaces and not on Gemini or Qdrant directly. That's why the tests can swap in fakes, and why changing the LLM or vector database means writing one new class.

## Configuration

All settings are environment variables (see `.env.example`):

| Variable | Default | |
|---|---|---|
| `DATABASE_URL` | required | PostgreSQL URL |
| `GEMINI_API_KEY` | required | |
| `CHAT_MODEL` | `gemini-3.5-flash-lite` | fast, and was available on the free tier when tested |
| `CHAT_FALLBACK_MODELS` | `gemini-3.8-flash` | tried in order if the main model is overloaded (503/429) |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | |
| `EMBEDDING_DIMENSIONS` | `768` | must match the Qdrant collection |
| `REDIS_URL` | `redis://localhost:6379/0` | |
| `QDRANT_URL` / `QDRANT_API_KEY` | `http://localhost:6333` / none | |
| `RETRIEVAL_TOP_K` | `4` | chunks given to the LLM |
| `CHAT_HISTORY_MESSAGES` | `20` | messages kept per session |
| `TIMEZONE` | `Asia/Kathmandu` | used to understand booking dates |

## Error handling

| Status | When |
|---|---|
| 400 | empty file, no extractable text, overlap ≥ size, damaged/encrypted PDF |
| 404 | unknown document / booking |
| 413 | file larger than `MAX_UPLOAD_MB` |
| 415 | not a `.pdf` / `.txt` file |
| 422 | invalid request body (FastAPI/Pydantic validation) |
| 503 | Gemini, Qdrant or Redis unavailable (after retries and model fallback) |

Every error uses the same shape: `{"detail": "..."}`.
