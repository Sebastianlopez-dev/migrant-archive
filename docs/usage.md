# Using Migrant Archive

This guide goes from raw videos to the chat widget. Every command runs from the repository root unless it says otherwise.

## Setup

You need Python 3.12, [uv](https://docs.astral.sh/uv/) and `ffmpeg` (`brew install ffmpeg` on macOS, `apt install ffmpeg` on Linux).

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env
```

Set these keys in `.env`:

| Key | Needed for | Where to get it |
| --- | --- | --- |
| `GEMINI_API_KEY` | Embeddings, the agent, the evaluation | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) |
| `GROQ_API_KEY` | Voice input in the widget | [console.groq.com](https://console.groq.com) |
| `LANGSMITH_API_KEY` | Tracing (optional) | [smith.langchain.com](https://smith.langchain.com) |

## 1. Ingest and transcribe

The repository already has 10 transcripts in `data/raw/whisper/`. Skip this step unless you add videos.

| Strategy | Script | Quality | Speed (4-minute video) | Use it for |
| --- | --- | --- | --- | --- |
| Colab GPU | `backend/core/ingestion_colab.py` | Best (`large-v3`) | About 15 s | Batches and long videos |
| faster-whisper, local | `backend/core/ingestion_audio.py` | Good | About 2 min on CPU | Short videos |
| YouTube captions | `backend/core/ingestion_caption.py` | Low, no punctuation | Instant | Quick tests only |

For Colab, open [notebooks/transcribe_video_colab.ipynb](../notebooks/transcribe_video_colab.ipynb). For a local run:

```bash
python backend/core/ingestion_audio.py --url "VIDEO_URL" --lang es
```

| Flag | Default | Values |
| --- | --- | --- |
| `--url` | required | YouTube video URL |
| `--lang` | `es` | `es`, `en`, `ca` |
| `--model` | `small` | `tiny`, `base`, `small`, `medium`, `large-v3` |
| `--device` | `auto` | `auto`, `cpu`, `cuda` |
| `--output-dir` | `data/raw/whisper` | any directory |
| `--audio-dir` | `data/audio` | any directory |

The output is `data/raw/whisper/{video_id}.json`. The audio is cached in `data/audio/`, so a second run on the same video skips the download. The captions script writes to `data/raw/captions/` instead and takes `--lang es en` as a priority list.

## 2. Build the index

```bash
python backend/scripts/rebuild_index.py
```

This deletes the ChromaDB collection and re-embeds every JSON in `data/raw/whisper/` into `data/chroma/`. Run it again after you add videos or change chunking or the embedding model. Use `--raw-dir` and `--chroma-dir` to change the paths.

`data/chroma/` is not in git, so a fresh clone must run this once.

## 3. Query

Four scripts, from no API to full agent:

| Command | Memory | LLM answer | API calls |
| --- | --- | --- | --- |
| `python backend/scripts/quick_search.py "FilmiG"` | None | No | None |
| `python backend/scripts/rag_test.py` | None | No | Embeddings |
| `python backend/scripts/cero-01.py "question"` | Last 5 turns | Yes | Embeddings and chat |
| `python backend/scripts/agent_cli.py` | Last 5 turns | Yes, with tools | Embeddings and chat |

- `quick_search.py` matches keywords in the stored chunks. `--all` prints the full text of every chunk.
- `rag_test.py` is an interactive prompt that prints the closest chunks with similarity scores. `--top-k N` sets how many (default 3).
- `cero-01.py` is a self-contained LangChain script. `--verbose` shows the source chunks. Without a question it opens a prompt.
- `extract_sample.py` reads chunks in order, without searching, to check that the data survived. `--source chroma|json|both` and `--chars N` (default 5000) control it.

## 4. Agent CLI

```bash
python backend/scripts/agent_cli.py
```

Type `history` to print the message buffer and `quit` or `salir` to leave. Memory is cleared on exit. Questions that exercise each tool:

| Question | Tool |
| --- | --- |
| `Que videos tienes?` | `list_videos` |
| `Que videos son de 2024?` | `list_videos` with a year filter |
| `Dame informacion del video Escrituras Otras` | `get_video_info` |
| `Que dice Safia El Aaddam sobre racismo?` | `search_transcripts`, scoped to a speaker's topic |
| `Y que libros ha escrito?` | Memory: refers to the previous answer |

The model defaults to `gemini-2.5-flash`. Set `GEMINI_MODEL` to change it.

## 5. Web widget

Start the API, then the frontend:

```bash
uv run uvicorn backend.api.main:app --reload --port 8000   # terminal 1
cd frontend && pnpm install && pnpm dev                    # terminal 2
```

Open `http://localhost:5173`. Click the Cero avatar at the bottom right to open the side panel. The panel shows three suggestion cards; type a question or click one. Answers link to the YouTube video at the right second.

- Voice: the microphone button records up to 30 seconds and needs `GROQ_API_KEY` on the API side.
- Language: the selector in the panel header changes the interface, the answer language and the voice hint. Changing it starts a new session.
- The Vite dev server proxies `/api/*` to `http://localhost:8000`.

## 6. Demo page and embed

```bash
cd frontend && pnpm build:widget    # writes frontend/dist-widget/cero-widget.iife.js
cd frontend && pnpm dev             # API must be running
```

| URL | What it shows |
| --- | --- |
| `http://localhost:5173/index-demo/` | A local copy of the Plataforma Cero home page with the widget inside |
| `http://localhost:5173/embed-demo.html` | A minimal page with the two-line install |

The install is a script and a custom element:

```html
<script src="https://YOUR_HOST/cero-widget.iife.js"></script>
<cero-chat-widget api-base-url="https://YOUR_API" asset-base-url="https://YOUR_HOST"></cero-chat-widget>
```

If you load the script with `async` or `defer`, set `asset-base-url` so the widget finds its icons. The API must list the page origin in `ALLOWED_ORIGINS`.

## 7. Tracing with LangSmith

Add these to `.env` and run the agent or the API as usual. No code change is needed.

```text
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=...
LANGSMITH_PROJECT=migrant-archive
```

Traces show LLM calls, tool calls, latency and token usage at [smith.langchain.com](https://smith.langchain.com). The test suite forces `LANGSMITH_TRACING=false`.

## 8. Evaluate

```bash
uv run python backend/evaluation/cache_answers.py    # runs the agent on the Q&A set, writes eval_cache.json
uv run python backend/evaluation/evaluate.py         # scores the cached answers with RAGAS
```

`evaluate.py` takes `--metrics faithfulness,answer_relevancy`, `--from-cache PATH` and `--output PATH`. Results are in [architecture.md](architecture.md#evaluation).

## Troubleshooting

| Problem | Cause | Fix |
| --- | --- | --- |
| `GEMINI_API_KEY not set` | No `.env` or no key | Copy `.env.example` to `.env` and set the key |
| `/api/ask` returns 503 | Same, on the API side | Set the key and restart the API |
| Voice returns 503 | `GROQ_API_KEY` missing or rejected | Set a valid Groq key |
| Widget says "Failed to fetch" | API not running on port 8000 | Start it with the `uvicorn` command above |
| `ffmpeg not found` | Missing system package | Install `ffmpeg` |
| ChromaDB `InvalidDimensionException` | Index built with another embedding model | Delete `data/chroma/` and run `rebuild_index.py` |
| `pnpm: command not found` | pnpm not installed | `npm install -g pnpm` |
| `ModuleNotFoundError: langchain_classic` | Dependencies not installed in the venv | `uv pip install -r requirements.txt` |
| Colab session disconnects | Free tier | Use a T4 runtime and keep the tab open |
