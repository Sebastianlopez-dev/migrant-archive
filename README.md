# Migrant Archive

**Ask long YouTube videos about migrant narratives and get the exact moment back.**

Cero is a chat agent over the FILMIG / Plataforma Cero video archive. It answers from the transcripts and links each answer to the video and timestamp it came from.

- **Grounded**: answers come from retrieved transcript chunks, with video, title and time range as sources.
- **Conversational**: the agent keeps the last 5 turns per session, so follow-up questions work.
- **Embeddable**: a chat widget with voice input and 6 languages (EN, ES, CA, FR, PT, DE), built as a single script tag.
- **Evaluated**: RAGAS scores on a curated Q&A set (faithfulness 0.96, answer relevancy 0.78).

<img src="data/images/cero-click.png" alt="Cero, the mascot of the chat agent" width="240">

## How it works

1. Transcribe the videos with Whisper and save one JSON per video in `data/raw/whisper/`.
2. Split each transcript into overlapping chunks and embed them with `gemini-embedding-2`.
3. Store the chunks in ChromaDB with video, year and channel metadata.
4. A Gemini 2.5 Flash agent picks one of three tools (`list_videos`, `get_video_info`, `search_transcripts`) and answers in the selected language.
5. A FastAPI backend serves the agent to the chat widget.

## Run it

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env                       # set GEMINI_API_KEY (and GROQ_API_KEY for voice)
python backend/scripts/rebuild_index.py    # builds data/chroma from the 10 transcripts in the repo
uv run uvicorn backend.api.main:app --reload --port 8000
```

In a second terminal, run `cd frontend && pnpm install && pnpm dev`, then open `http://localhost:5173`. For the terminal agent, run `python backend/scripts/agent_cli.py`. You also need `ffmpeg` to transcribe new videos.

## More

- Ingest, index, query, widget, demo page, tracing, troubleshooting → [docs/usage.md](docs/usage.md)
- Status, build from source, commands, layout, tests → [docs/development.md](docs/development.md)
- Pipeline, chunking, ChromaDB, agent, API, voice, evaluation → [docs/architecture.md](docs/architecture.md)
- Project report → [docs/migrant-archive-agent.pdf](docs/migrant-archive-agent.pdf)
- Presentation slides → [presentation/migrant-archive-slides.html](presentation/migrant-archive-slides.html)

Migrant Archive: narratives that resist.
