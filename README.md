# 🧠 DocuMind AI

A production-style **Retrieval-Augmented Generation (RAG)** application that lets you upload your own documents and chat with them using a **local LLM** — no data ever leaves your machine.

Built with **LlamaIndex**, **FastAPI**, **Streamlit**, **ChromaDB**, and **Ollama**, and hardened against real-world PDF edge cases (multi-column tables, mixed French/Arabic script, long structured syllabi) rather than just tested on toy inputs.

---

## Why this project

Most RAG demos are built and tested against a clean paragraph or two of English text. This one wasn't — it was stress-tested against a genuinely difficult 90-page real-world PDF (a university course catalog with dense multi-column schedule tables, French and Arabic text, and deeply nested syllabus content) until it produced accurate, correctly-attributed answers. That process surfaced — and fixed — several failure modes that don't show up in a "hello world" RAG tutorial. See [Engineering Notes](#-engineering-notes--problems-found-and-fixed) below for specifics.

---

## ✨ Features

- 📤 **Upload documents** (PDF, DOCX, TXT, Markdown) directly from the chat sidebar — instantly chunked, embedded, and indexed, no page navigation required
- 💬 **Chat with your documents** using a locally-running LLM (Ollama)
- 📎 **Source attribution** — every answer cites the document, page, and text snippet it came from
- 🕘 **Persistent chat history** per session
- 👍👎 **Feedback system** stored in SQLite
- 🔍 **Hybrid search** (vector + BM25) for better retrieval quality
- 📊 **Simple admin analytics** page
- 🗂️ **Table-aware PDF extraction** — schedule/data tables are parsed row-by-row so values (e.g. a course's coefficient) can never be silently mixed up with a neighboring row
- 🛡️ **Grounded, refusal-capable prompting** — the LLM is explicitly instructed to say "not found" rather than fabricate an answer when context is missing
- 🐳 Fully containerized with **Docker Compose**
- ✅ CI pipeline with Ruff, mypy, and pytest

---

## 🏗️ Architecture

![DOCUMINDAI Architecture](./img/Documind.png)

**Request flow:** `User question → LlamaIndex retriever (vector + BM25) → relevant chunks → strict grounded prompt → Ollama LLM → answer with sources`

**Ingestion flow:** `File upload → PyMuPDF (prose) + pdfplumber (tables, row-by-row) → chunking → embedding → ChromaDB`

---

## 🧰 Tech Stack

| Layer               | Technology                          |
|---------------------|--------------------------------------|
| Language            | Python 3.13+                        |
| Package manager     | uv                                   |
| Backend             | FastAPI                             |
| Frontend            | Streamlit (single-surface chat + upload) |
| RAG framework       | LlamaIndex                          |
| Vector database     | ChromaDB                            |
| Embeddings          | BAAI/bge-small-en-v1.5               |
| Local LLM           | Ollama (llama3.1:8b by default)      |
| PDF text extraction | PyMuPDF (prose)                      |
| PDF table extraction| pdfplumber (structured, per-row)     |
| Relational DB       | SQLite                              |
| Testing             | pytest                              |
| Linting             | Ruff                                |
| Formatting          | Ruff Formatter                      |
| Type checking       | mypy                                 |
| Containerization    | Docker, Docker Compose               |
| CI/CD               | GitHub Actions                       |

---

## 📁 Project Structure

```
documind-ai/
├── app/
│   ├── api/
│   │   ├── routes/          # chat, upload, feedback, health endpoints
│   │   └── schemas.py       # Pydantic request/response models
│   ├── rag/
│   │   ├── engine.py        # LlamaIndex + ChromaDB + Ollama wiring
│   │   ├── ingestion.py     # Table-aware PDF loading & chunking pipeline
│   │   └── query_engine.py  # Retrieval (hybrid) + grounded prompt + synthesis
│   ├── database/
│   │   ├── models.py        # SQLAlchemy ORM models
│   │   └── session.py       # DB engine/session management
│   ├── services/             # Business logic layer
│   ├── config/               # Settings & logging
│   └── main.py               # FastAPI app factory
├── frontend/
│   ├── app.py                 # Chat page with integrated sidebar upload
│   └── pages/                 # Analytics page
├── tests/                     # pytest test suite
├── scripts/                   # Helper shell scripts
├── .github/workflows/ci.yml   # CI pipeline
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── .env.example
```

---

## 🚀 Installation

### Prerequisites

- Python 3.13+
- [uv](https://github.com/astral-sh/uv)
- [Ollama](https://ollama.com) installed locally (for non-Docker use)
- Docker & Docker Compose (for containerized use)

### Local setup

```bash
git clone <this-repo>
cd documind-ai
cp .env.example .env
uv venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
uv pip install -e ".[dev]"
pip install pymupdf pdfplumber  # table-aware PDF extraction
```

---

## ▶️ Running Locally

1. Start Ollama and pull the default model:

   ```bash
   ollama serve &
   ollama pull llama3.1:8b
   ```

2. Start the backend:

   ```bash
   uvicorn app.main:app --reload
   ```

3. Start the frontend (in a separate terminal):

   ```bash
   streamlit run frontend/app.py
   ```

4. Open **http://localhost:8501** to use the app, and **http://localhost:8000/docs** for the interactive API docs.

Or simply run both with:

```bash
bash scripts/run_local.sh
```

---

## 🐳 Running with Docker

```bash
docker compose up --build
```

This starts three containers: **Ollama**, **FastAPI backend**, and **Streamlit frontend**, fully networked together with persistent volumes for uploaded documents, the Chroma vector store, and the SQLite database.

Once Ollama is up, pull the model into the container:

```bash
docker exec documind-ollama ollama pull llama3.1:8b
```

Then visit **http://localhost:8501**.

---

## 🤖 Using Ollama

DocuMind AI uses [Ollama](https://ollama.com) to run the LLM entirely locally. You can swap models by setting `OLLAMA_MODEL` in your `.env` file (e.g. `mistral`, `qwen2.5`, `llama3.1:70b`) — just make sure the model is pulled first.

**GPU note:** on consumer GPUs with limited VRAM (tested on an RTX 4050, 6GB), the default `context_window` can force partial CPU offload, cutting throughput dramatically (~8x slower in testing). Tuning `context_window` down to fit available VRAM restored near-full GPU utilization — see Engineering Notes below.

---

## 🔧 Engineering Notes — problems found and fixed

This section exists because the interesting part of building a RAG system isn't the happy path — it's what breaks on real documents. These were all found and fixed by testing against a genuinely messy real-world PDF, not synthetic test data.

| Problem | Root cause | Fix |
|---|---|---|
| Retrieved source text was unreadable binary noise | Default `pypdf` extraction failed on a PDF with mixed French/Arabic script and dense tables | Switched PDF prose extraction to **PyMuPDF**, which handles complex encodings far more reliably |
| Numeric table values (e.g. a course's Coefficient/Crédits) were wrong or swapped with a neighboring row | Flattening a table to plain text destroys column structure — numbers become ambiguous, unlabeled sequences | Added **pdfplumber**-based table extraction that emits **one chunk per table row**, with column headers explicitly paired to each value (`Coeff.: 4`, `Crédits: 6`), so retrieval can't blend adjacent rows |
| Long, multi-chapter syllabus sections were returned incomplete and inconsistently between retries | `top_k` and `chunk_size` were tuned for short answers, not multi-page structured content; default LLM sampling was non-deterministic | Tuned `chunk_size`/`top_k`/`context_window` for long-content retrieval; set `temperature=0.0` for reproducible output |
| The model fabricated a plausible-sounding but entirely invented answer when a course had no syllabus content in the source PDF | Default RAG prompting encourages "being helpful" over admitting missing information | Added a **strict grounding prompt** that explicitly instructs the model to respond with a clear "not found" message rather than speculate |
| Answers were correct but restated raw table/context text before the actual answer | Small local LLMs (8B-class) tend to "show their work" unless explicitly told not to | Extended the prompt template with explicit response-format rules: answer only, no context echoing, no meta-commentary |

**Takeaway:** a RAG pipeline that only works on clean single-column English prose isn't actually solved — table structure, non-English/mixed-script text, and long structured documents are where most naive implementations break, and where the real engineering work in this project went.

---

## 🖼️ Example Screenshots

> _Add real screenshots here before publishing._

- `docs/screenshots/chat.png` — Chat interface with integrated upload and source attribution
- `docs/screenshots/analytics.png` — Admin analytics dashboard

---

## 🧪 Testing & Quality

```bash
pytest --cov=app
ruff check .
ruff format --check .
mypy app
```

All checks run automatically in CI on every push (see `.github/workflows/ci.yml`).

---

## 🛣️ Future Improvements

- Streaming token-by-token responses in the UI
- Query rewriting / expansion via LLM
- Cross-encoder reranking of retrieved chunks
- OCR fallback for scanned/image-only PDF pages
- Multi-user authentication and per-user document scoping
- Concurrent-request handling / hosted inference option for multi-user scale
- Deployment manifests for Kubernetes

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.