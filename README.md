# DocuMind AI

It's a local **Retrieval-Augmented Generation (RAG)** app: upload your documents (PDF, DOCX, TXT,
Markdown) and ask questions about them in French, Arabic or English. Answers come only from your
files, with numbered citations and the page each passage comes from. Everything runs on your
machine (Ollama for the LLM, Hugging Face models for embeddings and reranking, ChromaDB and SQLite
for storage). No document or question leaves the computer.

It is tuned for university catalogs and syllabi: PDFs full of tables ("Semestre 3" rows, modules,
coefficients, credits), mixed French/Arabic text, and long structured course descriptions.

- Backend: Python, FastAPI, LlamaIndex 0.14, ChromaDB, SQLite (SQLAlchemy)
- Web interface: plain HTML/CSS/JavaScript in `web/`, served by the backend at `/`
- Models: Ollama LLM `qwen3.5:4b`, embedder `Qwen/Qwen3-Embedding-0.6B`, reranker
  `BAAI/bge-reranker-v2-m3`
- Docker: multi-stage, non-root image with GPU support (`Dockerfile`, `docker-compose.yml`)

---

## Screenshots

Answers the app produced for a 90-page university programme (French) and the ResNet paper.

**Start screen**: indexed documents, recent conversations, example questions in French and Arabic.

![Start screen](img/home.png)

**Answer with its sources**: every claim cites a passage; *3 sources* opens them with the
matching page.

![Answer with highlighted sources](img/answer-with-sources.png)

**Lookup and syllabus questions** on the course catalog: one value for a coefficient, the full
chapter list for a course programme.

![Coefficient and syllabus answers](img/syllabus-answer.png)

**On a phone**: the sidebar slides in from the menu button.

<p>
  <img src="img/mobile.png" alt="Conversation on a phone" width="300">
  <img src="img/mobile-sidebar.png" alt="Sidebar on a phone" width="300">
</p>

---

## How it works

### Ingestion (upload)

```
upload ─► sanitize name, check extension and size, save to a unique temporary file
       ─► per-file-name lock (two uploads of the same file never interleave)
       ─► extract
            PDF : PyMuPDF prose + pdfplumber tables (table areas masked out of the prose)
                  Unicode NFKC, tatweel / soft hyphens / bidi marks removed,
                  repeated headers and footers removed, headings from font size / bold / keywords,
                  1- or 2-column reading order
            DOCX: paragraphs, Word heading styles, tables
            TXT / MD: paragraphs, "#" headings
       ─► section-aware chunks (~400 tokens, 60 overlap) carrying section_path and pages,
          one chunk per table row ("Matière: Compilation / Coef: 4 / Section: Semestre 3"),
          Markdown table chunks of 8 rows with the header repeated
       ─► embed with the resident fp16 GPU embedder (the LLM stays loaded), or the CPU
          model if CUDA is unavailable
       ─► insert the new chunks into ChromaDB, THEN delete the previous version's chunks
       ─► move the file into uploaded_documents\, keep one document record per file name
```

Chunk ids contain the SHA-256 of the file, so a changed file gets new ids. If anything fails
during a re-upload, the previous version stays indexed.

### Question

```
question ─► rewrite follow-ups with the last 3 turns of history (LLM)
         ─► intent: lookup / list / section / general  (sets passage count and answer length)
         ─► hybrid retrieval: dense (ChromaDB) + BM25 with French stemming, fused with
            reciprocal-rank fusion (20 candidates each)
         ─► cross-encoder rerank (probabilities 0-1)
         ─► relevance gate: if even the BEST passage scores below RERANK_THRESHOLD, answer
            "not found" without calling the LLM
         ─► section expansion for syllabus / programme questions
         ─► Ollama answers in the question's language with [n] citations
         ─► sources = the passages the answer cites (none for a "not found" answer)
```

### Models and GPU memory (6 GB card)

| Model | Role | Where | Approx. memory |
|---|---|---|---|
| `qwen3.5-text:4b` (Ollama, Q4) | answers, follow-up rewriting | GPU | ~2.8 GB with an 8k context (q8_0 KV cache) |
| `BAAI/bge-reranker-v2-m3` | reranking | GPU, fp16 | ~1.2 GB |
| `Qwen/Qwen3-Embedding-0.6B` | question and upload embedding | GPU, fp16 | ~1.2 GB + activations |

#### Everything on a 6 GB GPU

All three models stay on the GPU together: about 5.3-5.6 GB with the CUDA context. This fits
only with the **text-only** LLM: `qwen3.5:4b` ships a vision projector (~370 MB of VRAM) that
DocuMind never uses. Create the text-only copy once (same weights file, no extra disk):

```bat
powershell -ExecutionPolicy Bypass -File scripts\create_text_model.ps1
```

then set `OLLAMA_MODEL=qwen3.5-text:4b` in `.env`. Check with `nvidia-smi` after the first
question: memory used should stay under ~5.8 GB. If you get CUDA out-of-memory errors, see
[Troubleshooting](#troubleshooting).

---

## Setup (Windows 11, Command Prompt)

Use **Command Prompt** (in VS Code: terminal dropdown ► *Command Prompt*) or the *Anaconda
Prompt*. If `conda` is not recognised in Command Prompt, run `conda init cmd.exe` once from the
Anaconda Prompt and open a new terminal.

### 1. Python environment

```bat
cd C:\documind-ai
conda create -n pytorch_env python=3.12 -y
conda activate pytorch_env
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install --upgrade -e ".[dev]"
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The last line must print `True`. Install PyTorch **before** the project, otherwise pip installs
the CPU-only build from PyPI.

### 2. Ollama

Install Ollama from https://ollama.com, then set its GPU options. These are **Ollama's own
settings**: Windows environment variables read by the Ollama server, not values from `.env`.

```bat
setx OLLAMA_FLASH_ATTENTION 1
setx OLLAMA_KV_CACHE_TYPE q8_0
setx OLLAMA_NUM_PARALLEL 1
setx OLLAMA_MAX_LOADED_MODELS 1
```

`setx` only affects programs started afterwards: **quit Ollama** (tray icon ► Quit) and start it
again, and **restart VS Code** (and any open terminals). Then download the model:

```bat
ollama pull qwen3.5:4b
ollama list
```

If `qwen3.5:4b` is not available, use `ollama pull qwen3:4b-instruct-2507-q4_K_M` and set
`OLLAMA_MODEL=qwen3:4b-instruct-2507-q4_K_M` in `.env`.

### 3. Configuration

```bat
copy .env.example .env
```

Edit `.env` if needed (see [Configuration](#configuration)). Relative paths in it are resolved
against the project folder, whatever folder you start the app from.

---

## Running

- **VS Code**: select the `pytorch_env` interpreter (Ctrl+Shift+P ► *Python: Select Interpreter*)
  and press **F5** (configuration *DocuMind: backend + web UI (uvicorn)* in `.vscode\launch.json`).
- **Command Prompt**:

  ```bat
  conda activate pytorch_env
  cd C:\documind-ai
  set PYTHONUTF8=1
  uvicorn app.main:app --host 127.0.0.1 --port 8000
  ```

Open **http://localhost:8000**. The interactive API documentation is at
http://localhost:8000/docs.

First run downloads (cached in `%USERPROFILE%\.cache\huggingface`):

- the embedder, about **1.2 GB**, at startup (the server starts once it is loaded);
- the reranker, about **2.3 GB**, on the **first question** (that question is slow).

Data is stored in the project folder: `chroma_db\` (vectors), `app.db` (documents list, chat
history, feedback), `uploaded_documents\` (your files) and `log\documind.log`.

## Running with Docker

The image holds the backend and the web interface. Ollama keeps running on your computer (it
already uses the GPU there), and the container reaches it at `host.docker.internal:11434`.

Requirements: Docker Desktop with the WSL 2 backend, a recent NVIDIA driver (GPU support in
WSL 2 comes with it), and Ollama running with the model from `.env` pulled.

```bat
copy .env.example .env
docker compose up -d --build
docker compose logs -f
```

Open **http://localhost:8000**. The first build downloads about 3 GB of Python packages
(PyTorch with CUDA); later builds reuse that layer and only copy the changed source. The image
is about 6 GB, over 80% of it PyTorch's CUDA libraries; the CPU-only build below leaves them out. The first
start downloads the embedder into the `documind-data` volume, so the container reports
*healthy* only once it is loaded (`docker ps` shows the status).

| What | Where |
|---|---|
| Documents, vectors, database, logs, model cache | volume `documind-data`, mounted at `/data` |
| Settings | your `.env` (paths and Ollama address are set by `docker-compose.yml`) |
| Port | `127.0.0.1:8000`: reachable from this computer only |

Useful commands:

```bat
docker compose down
docker compose up -d
docker images documind-ai
docker build -t documind-ai:cpu --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu .
```

`docker compose down` keeps your data (add `-v` to delete the volume too). The CPU-only build
needs no NVIDIA driver: set `EMBEDDING_DEVICE=cpu` and `RERANKER_DEVICE=cpu` in `.env` and remove
the `deploy:` block from `docker-compose.yml`.

**"Language model offline" in Docker only.** On Windows, Ollama accepts connections from this
computer only by default. Allow the container: `setx OLLAMA_HOST 0.0.0.0`, quit and restart
Ollama, and if Windows Firewall asks, allow **private networks only**.

### API

| Method | Route | Purpose |
|---|---|---|
| GET | `/health` | status, Ollama reachable, number of indexed passages |
| POST | `/upload` | upload one file (multipart field `file`) and index it |
| GET | `/upload` | list documents and their status |
| POST | `/chat` | `{"question": "...", "session_id": "..."}` ► answer + sources |
| GET | `/chat/history/{session_id}` | conversation history |
| POST | `/feedback` | thumbs up/down on an answer |
| GET | `/feedback/summary` | feedback counts |

The API has no CORS headers on purpose: only the page served by the app itself can call it, so
other websites open in your browser cannot read your documents.

---

## Configuration

All settings live in `.env` (template: `.env.example`). Defaults:

| Setting | Default | Meaning |
|---|---|---|
| `APP_NAME` | `DocuMind AI` | name shown in the API docs and `/health` |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`... |
| `LOG_DIR` | `./log` | folder of `documind.log` (UTF-8, rotated at 10 MB, kept 7 days) |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `OLLAMA_MODEL` | `qwen3.5:4b` | LLM (fallback: `qwen3:4b-instruct-2507-q4_K_M`) |
| `OLLAMA_REQUEST_TIMEOUT` | `180.0` | seconds |
| `LLM_CONTEXT_WINDOW` | `8192` | Ollama `num_ctx` |
| `LLM_MAX_OUTPUT_TOKENS` | `1024` | Ollama `num_predict` |
| `EMBEDDING_MODEL` | `Qwen/Qwen3-Embedding-0.6B` | embedder (changing it requires re-indexing) |
| `EMBEDDING_QUERY_INSTRUCTION` | *(retrieval instruction)* | prompt prepended to questions |
| `EMBEDDING_MAX_LENGTH` | `1024` | tokens per chunk for the embedder |
| `EMBEDDING_DEVICE` | `cuda` | device of the embedder for questions and uploads (CPU if CUDA is missing) |
| `INGEST_ON_GPU` | `true` | only with `EMBEDDING_DEVICE=cpu`: embed uploads with a temporary fp16 GPU copy |
| `RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | cross-encoder |
| `RERANKER_DEVICE` | `cuda` | `cpu` if the GPU runs out of memory |
| `RERANKER_MAX_LENGTH` | `512` | tokens per (question, passage) pair |
| `RERANK_THRESHOLD` | `0.1` | "not found" when the best passage scores below this probability |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | vector store folder |
| `CHROMA_COLLECTION_NAME` | `documind_v2` | collection name |
| `SQLITE_DB_PATH` | `./app.db` | SQLite database |
| `UPLOAD_DIR` | `./uploaded_documents` | stored copies of uploaded files |
| `MAX_UPLOAD_SIZE_MB` | `50` | upload size limit |
| `CHUNK_SIZE` | `400` | tokens per text chunk |
| `CHUNK_OVERLAP` | `60` | tokens shared by consecutive chunks |
| `TABLE_ROWS_PER_CHUNK` | `8` | rows per Markdown table chunk (fits the reranker's 512 tokens) |
| `RETRIEVAL_CANDIDATES` | `20` | candidates per retriever (dense and BM25) before reranking |
| `CONTEXT_TOKEN_BUDGET` | `5000` | excerpt tokens sent to the LLM (must fit in the context window) |
| `USE_HYBRID_SEARCH` | `true` | add BM25 to dense retrieval |
| `USE_RERANKING` | `true` | cross-encoder reranking and relevance gate |
| `HISTORY_TURNS` | `3` | question/answer turns used to rewrite follow-ups |
| `ENABLE_OCR` | `false` | OCR image-only PDF pages (needs Tesseract) |

Changing chunking or table settings applies to files uploaded afterwards: upload a file again to
re-index it.

---

## Troubleshooting

**`conda activate` fails in the VS Code terminal with "running scripts is disabled on this
system".** The terminal is PowerShell. Either switch it to Command Prompt (terminal dropdown ►
*Command Prompt*), or allow local scripts once in PowerShell:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

**`torch.cuda.is_available()` prints `False`.** The CPU build of PyTorch is installed. Run
`pip uninstall -y torch` then `pip install torch --index-url https://download.pytorch.org/whl/cu128`,
and check that `nvidia-smi` shows your GPU (update the NVIDIA driver if it does not).

**The page says "Backend not running".** The server is not started or crashed at startup: look at
the terminal / F5 debug console, and at `log\documind.log`.

**The page says "Language model offline".** Ollama is not running or not at `OLLAMA_BASE_URL`.
Start Ollama, then check `ollama list` shows the model set in `OLLAMA_MODEL`.

**CUDA out of memory.** First make sure you use the text-only LLM (`OLLAMA_MODEL=qwen3.5-text:4b`,
see [Everything on a 6 GB GPU](#everything-on-a-6-gb-gpu)). Next, move the embedder back to the
CPU (`EMBEDDING_DEVICE=cpu`, ~0.2 s slower per question, ~2.5 GB of RAM). Last, put the reranker on the CPU (`RERANKER_DEVICE=cpu` in `.env`, slower
reranking), check that the `setx` Ollama settings above are active (restart Ollama), and close
other GPU programs (`nvidia-smi` lists them). Uploads fall back to CPU embedding by themselves; to
force it, set `INGEST_ON_GPU=false`.

**Scanned PDFs (no text, "No text could be extracted").** Install Tesseract
(https://github.com/UB-Mannheim/tesseract/wiki) with the French and Arabic language data, add its
folder to `PATH` (and set `TESSDATA_PREFIX` to its `tessdata` folder if needed), set
`ENABLE_OCR=true` in `.env`, restart the app and upload the file again.

**Port 8000 already in use.** Find and stop the other process:

```bat
netstat -ano | findstr :8000
taskkill /PID <the PID from the last column> /F
```

or start on another port: `uvicorn app.main:app --host 127.0.0.1 --port 8001`.

**An answer says "not found" but the information is in the document.** Find which stage dropped
it in `log\documind.log`:

```bat
findstr /C:"Ingested" log\documind.log
findstr /C:"relevance gate" log\documind.log
findstr /C:"RAG debug" log\documind.log
```

- `Ingested N chunks from file.pdf ({'text': .., 'table_row': .., 'table': ..})`: was the file
  indexed, and were its tables found? Very few `table_row` chunks for a table-heavy PDF means
  extraction is the problem.
- `relevance gate: refused (best=0.07 < threshold=0.1)`: retrieval found passages but the
  reranker judged even the best one irrelevant. Lower `RERANK_THRESHOLD` (calibrate it, see below)
  or rephrase with the words used in the document.
- `RAG debug: {... 'intent': 'list', 'top_scores': [...], 'context_chunks': 8}`: the passages
  reached the LLM, so the LLM answered "not found" from them. Check the `standalone_question`
  (follow-up rewriting) and the intent.

---

## Evaluation: calibrating `RERANK_THRESHOLD`

Write `eval\questions.jsonl`, one JSON object per line, with questions you know the answer to
(`expected_text` is a piece of text that must appear in a retrieved passage, `expected_page` is
optional) and questions the documents cannot answer (`"unanswerable": true`):

```json
{"question": "Quel est le coefficient de Compilation ?", "expected_text": "Coefficient: 4", "expected_page": 12}
{"question": "Liste les matières du semestre 3", "expected_text": "Semestre 3"}
{"question": "ما هو برنامج مادة الشبكات ؟", "expected_text": "الشبكات"}
{"question": "Quel est le prix du parking ?", "unanswerable": true}
```

Save it as UTF-8, then, with your documents uploaded:

```bat
conda activate pytorch_env
cd C:\documind-ai
set PYTHONUTF8=1
python scripts\eval_retrieval.py eval\questions.jsonl
python scripts\eval_retrieval.py eval\questions.jsonl --answers
```

It prints `HIT`/`MISS` and the best reranker score for each question, hit@1/@3/@10 and MRR, then
the score distribution of answerable vs. unanswerable questions. Set `RERANK_THRESHOLD` between
the lowest answerable score and the highest unanswerable score. `--answers` also generates the
answers (needs Ollama).

---

## Development

```bat
pytest
ruff check app tests scripts
```

The tests run offline: mock embedding model and LLM, temporary folders, no GPU, no model
download, and your `.env`, `chroma_db\`, `app.db`, `uploaded_documents\` and `log\` are never
touched.

```
app/api/routes/          chat, upload, feedback, health endpoints
app/api/schemas.py       request/response models
app/config/              settings (.env) and logging
app/database/            SQLAlchemy models and session
app/rag/pdf_extract.py   layout-aware PDF extraction (tables, headings, reading order)
app/rag/ingestion.py     chunking and crash-safe indexing
app/rag/engine.py        models, ChromaDB, BM25, reranker
app/rag/query_engine.py  retrieval, gate, prompting, citations
app/services/            upload and chat business logic
web/                     index.html, style.css, app.js (served at /)
images/                  screenshots used in this README
Dockerfile               multi-stage image (builder + slim non-root runtime)
docker-compose.yml       container with GPU, data volume, host Ollama
scripts/eval_retrieval.py  retrieval evaluation
tests/                   pytest suite
```

## License

MIT
