# Building and contributing

## Status

| Area | State |
| --- | --- |
| Ingestion: Colab GPU, local faster-whisper, YouTube captions | Works |
| Chunking, Gemini embeddings, ChromaDB index | Works |
| Agent (Cero) with 3 tools and per-session memory | Works |
| FastAPI backend, LangSmith tracing | Works |
| Chat widget, voice input, 6 languages | Works |
| Demo page, embeddable widget bundle | Works |
| Presentation deck (14 slides) | Done |
| RAGAS evaluation on 5 curated questions | Done; a larger set is future work |
| Deployment (Railway, Fly.io, Cloudflare compared) | Not done |
| Running inside the real Plataforma Cero site | Planned; needs approval from the content owner |

## Build from source

### Prerequisites

- Python 3.12 and [uv](https://docs.astral.sh/uv/): `curl -LsSf https://astral.sh/uv/install.sh | sh`.
- Node and pnpm for the frontend. `frontend/package.json` pins pnpm 11.8.0.
- `ffmpeg`, only to transcribe new videos.
- A Gemini API key. A Groq key (voice) and a LangSmith key (tracing) are optional.
- No GPU needed. `requirements.txt` pins `torch==2.2.2`, the last release with Intel macOS wheels.

### Install

Run from the repository root:

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env                       # then set GEMINI_API_KEY
python backend/scripts/rebuild_index.py    # builds data/chroma from data/raw/whisper
cd frontend && pnpm install
```

Then follow [Using Migrant Archive](usage.md) to run the agent and the widget.

## Commands

| Command | What it does |
| --- | --- |
| `python backend/scripts/rebuild_index.py` | Rebuild the ChromaDB index from the transcripts |
| `python backend/scripts/agent_cli.py` | Terminal chat with the agent |
| `uv run uvicorn backend.api.main:app --reload --port 8000` | API on port 8000 |
| `cd frontend && pnpm dev` | Widget dev server on port 5173, proxies `/api` to port 8000 |
| `cd frontend && pnpm build` | Type-check, then build the app into `frontend/dist/` |
| `cd frontend && pnpm build:widget` | Build the embeddable bundle into `frontend/dist-widget/` |
| `python -m pytest tests/ -v` | Full test suite |
| `uv run python backend/evaluation/cache_answers.py` | Cache agent answers for the evaluation |
| `uv run python backend/evaluation/evaluate.py` | RAGAS scores from the cache |

Environment variables (names only; values go in `.env`):

| Name | Used by | Default |
| --- | --- | --- |
| `GEMINI_API_KEY` | Embeddings, agent, evaluation | none, required |
| `GEMINI_MODEL` | Agent and `cero-01.py` | `gemini-2.5-flash` |
| `CHROMA_PERSIST_DIR` | Agent and `cero-01.py` | `data/chroma` |
| `GROQ_API_KEY` | `POST /api/transcribe` | none, needed for voice |
| `ALLOWED_ORIGINS` | API CORS, comma separated | `http://localhost:5173,http://127.0.0.1:5173` |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` | LangSmith, read by LangChain | tracing off |

## Layout

```text
backend/api/         FastAPI app: main.py, models.py, dependencies.py, routes/ (chat, transcribe)
backend/agents/      agent.py (agent factory, memory), tools.py (3 tools, speaker extraction)
backend/core/        ingestion*.py, embedding*.py, processor.py, vector_store.py
backend/scripts/     agent_cli.py, rebuild_index.py, rag_test.py, quick_search.py, extract_sample.py, cero-01.py
backend/evaluation/  evaluate.py, cache_answers.py, qa_dataset.json, eval_cache.json
frontend/src/        Widget modules (chat-widget, panel, fab, input-bar, message-list, zero-state, api-client, widget)
frontend/            index.html, embed-demo.html, index-demo/, vite.config.ts, vite.widget.config.ts
tests/               pytest suite, one file per area
data/                raw/whisper (transcripts), chroma (index, not in git), images, youtube-links.txt
notebooks/           Colab notebook for GPU transcription
presentation/        HTML slide deck
docs/                Guides and the project report PDF
openspec/            Specs, designs and proposals for each feature
```

Stack: Python 3.12, FastAPI, LangChain, ChromaDB, Gemini (`gemini-2.5-flash`, `gemini-embedding-2`), faster-whisper, Groq Whisper, RAGAS, LangSmith, TypeScript, Vite, pytest.

## Tests

```bash
source .venv/bin/activate
python -m pytest tests/ -v
```

Some tests skip without `GEMINI_API_KEY`. The frontend tests call `pnpm` and build the widget, so run `pnpm install` in `frontend/` first.

| Area | Files |
| --- | --- |
| Ingestion | `test_ingestion.py`, `test_faster_whisper_audio.py`, `test_faster_whisper_colab.py` |
| Embedding and chunking | `test_embedding.py`, `test_embedding_gemini.py`, `test_processor.py` |
| Vector store and scripts | `test_vector_store.py`, `test_extract_sample.py`, `test_rebuild_index.py`, `test_pipeline_e2e.py` |
| Agent | `test_agent.py`, `test_speaker_extraction.py` |
| API and frontend | `test_api.py`, `test_frontend.py`, `test_langsmith.py` |
| Evaluation and slides | `test_evaluation.py`, `test_presentation.py` |

`tests/conftest.py` sets `LANGSMITH_TRACING=false` for every test run, so tests never send traces.
