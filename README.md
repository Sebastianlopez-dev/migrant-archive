# Migrant Archive

**A multi-tool RAG agent that answers questions about a migrant video archive and links to the exact moment in each video.**

Plataforma Cero publishes long talks and readings about migration on YouTube, mostly in Spanish and Catalan, with weak auto-captions. Finding one quote means scrubbing through hours of video. Migrant Archive lets anyone ask in plain language, by text or voice, and get a grounded answer with the video and timestamp it came from.

![The Cero chat widget open on the Plataforma Cero demo page](docs/assets/widget.png)

## What it does

- **RAG pipeline**: transcribes videos with Whisper, chunks them, embeds them with Gemini (3072-dim) and stores them in ChromaDB with video, year and channel metadata.
- **Tool-calling agent**: a LangChain agent on Gemini 2.5 Flash picks between three tools (catalog, video details, semantic search) and keeps per-session memory.
- **API**: FastAPI serves chat, voice transcription (Groq Whisper) and session reset; API keys stay on the server.
- **Embeddable widget**: a TypeScript + Vite chat widget with voice input and 6 interface languages, shipped as one script tag.
- **Evaluated and traced**: RAGAS on a small curated Q&A set (faithfulness 0.96, answer relevancy 0.78); LangSmith traces every agent run.

**Stack:** Python · LangChain · Gemini 2.5 Flash · RAG · ChromaDB · FastAPI · faster-whisper · Groq Whisper · TypeScript · Vite · LangSmith · RAGAS · pytest

Final project of the AI Engineering Bootcamp. Slides and demo: [sebaslopez.com/projects/migrant-archive](https://www.sebaslopez.com/projects/migrant-archive).

## Run it

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env                       # set GEMINI_API_KEY (and GROQ_API_KEY for voice)
python backend/scripts/rebuild_index.py    # builds the index from the 10 transcripts in the repo
uvicorn backend.api.main:app --reload --port 8000
```

In a second terminal: `cd frontend && pnpm install && pnpm dev`, then open `http://localhost:5173`.

## More

- Ingest, index, query, widget, tracing, troubleshooting → [docs/usage.md](docs/usage.md)
- Status, commands, layout, tests → [docs/development.md](docs/development.md)
- Pipeline, agent, API, voice, evaluation → [docs/architecture.md](docs/architecture.md)
- Project report → [docs/migrant-archive-agent.pdf](docs/migrant-archive-agent.pdf)
