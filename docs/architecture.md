# Architecture

Migrant Archive turns long YouTube videos into a searchable archive and puts a chat agent in front of it.

```text
YouTube videos
  -> ingestion         transcript JSON per video (data/raw/whisper/)
  -> chunking          1000-token chunks, 200 overlap, title and [MM:SS] in the text
  -> embeddings        gemini-embedding-2, 3072 dimensions
  -> ChromaDB          collection migrant_archive (data/chroma/)
  -> agent "Cero"      Gemini 2.5 Flash, 3 tools, per-session memory
  -> FastAPI           POST /api/ask, POST /api/transcribe, DELETE /api/session/{id}
  -> chat widget       TypeScript custom element, voice, 6 languages
```

## Ingestion

Three strategies write the same `VideoData` JSON, defined in `backend/core/ingestion.py`, so everything after ingestion does not care which one was used.

| Strategy | File | Notes |
| --- | --- | --- |
| Colab GPU | `ingestion_colab.py` | `large-v3` on a free T4; best quality and about 10 times faster than local CPU |
| Local faster-whisper | `ingestion_audio.py` | Same Whisper model on CPU; fine for short videos |
| YouTube captions | `ingestion_caption.py` | No punctuation and broken on Spanish and Catalan code-switching; tests only |

faster-whisper replaced WhisperX because WhisperX had NumPy and CUDA conflicts on Colab, and the content is mostly single-speaker, so diarisation was not needed. Commands are in [usage.md](usage.md#1-ingest-and-transcribe).

## Chunking and embeddings

`backend/core/processor.py` splits text into chunks of 1000 tokens with 200 overlap. Tokens are estimated as `len(text) // 4`, which needs no tokenizer.

- Spanish sentences are long. A 1000-token chunk holds about 750 words, roughly 4 to 5 minutes of speech, which is usually one full answer or anecdote.
- The overlap keeps an idea that crosses a boundary in at least one chunk.
- Each chunk is built from `VideoData.enriched_text()`: the video title and description, then every segment prefixed with `[MM:SS]` (`[HH:MM:SS]` past one hour). `start_time` and `end_time` in the chunk metadata come from the first and last marker in the chunk.
- A JSON that only has plain `full_text` still works; it is chunked without timestamps.

`EmbeddingProvider` in `backend/core/embedding.py` is the abstract contract, and `embedding_gemini.py` implements it with `gemini-embedding-2` (3072 dimensions). The SDK does not batch this model, so each text is embedded in its own call. BGE-M3 was removed; Gemini is the only provider.

## ChromaDB

`backend/core/vector_store.py` wraps one persistent collection, `migrant_archive`. Each chunk has the metadata `video_id`, `title`, `chunk_index`, `start_time`, `end_time`, `channel` and `year`.

| Call | Result |
| --- | --- |
| `search(query_embedding, top_k)` | Nearest chunks by squared-L2 distance, which ranks like cosine on normalized vectors |
| `search(..., video_id=...)` | Only chunks from one video |
| `search(..., year=..., channel=...)` | Compound filter through ChromaDB `$and` / `$or` |
| `get_video_metadata(video_id)` | Title, year, channel and chunk count from the first chunk |

ChromaDB needs no keys or services, which is enough for 10 videos and a few hundred chunks. Chunk IDs are `{video_id}_chunk_{index}`, and adding an ID twice fails, so a re-index goes through `rebuild_index.py`, which deletes the collection first.

## Agent

`backend/agents/agent.py` builds the agent with `create_tool_calling_agent` and an `AgentExecutor` (`max_iterations=10`, intermediate steps returned so sources can be parsed). The model is `gemini-2.5-flash` at temperature 0.2, forced to call tools through `function_calling_config` mode `ANY`.

| Tool | Parameters | Purpose |
| --- | --- | --- |
| `list_videos` | `year`, `speaker`, `channel` | List and filter videos; catalog fields from ChromaDB, speakers from the JSON |
| `get_video_info` | `video_id` | Title, year, channel, description and speakers for one video |
| `search_transcripts` | `query`, `video_id`, `year`, `channel` | Semantic search over chunks |

Design decisions:

- **Native tool calling instead of ReAct text parsing.** The text parser failed on about 30% of Spanish queries.
- **Narrow, then search.** The system prompt tells the agent to find the relevant videos with `list_videos` and `get_video_info` first, then run `search_transcripts` scoped to one `video_id`. If a scoped search returns nothing, it drops the filter and tries broader keywords.
- **Tools are mandatory.** The prompt forbids answering from the model's own knowledge, and answers cite the video title, video ID and timestamp.
- **Language.** The system prompt has a `{language}` slot filled from the request, so the agent answers in the selected language.
- **Speakers.** `tools.py` reads speakers from the video description with five patterns (`Participantes:`, `Nos acompanan:`, `convoca a:`, `Modera:`, title fallback) and normalizes Unicode math-bold characters.

## Memory

`RunnableWithMessageHistory` replaces the deprecated `ConversationBufferMemory`. Each `session_id` has its own `BoundedChatMessageHistory`, an in-memory history that drops the oldest messages beyond `MAX_HISTORY_MESSAGES = 10`, which is 5 question and answer turns. Sessions are cleared on CLI exit and by `DELETE /api/session/{id}`. They are lost when the API restarts.

## API

`backend/api/main.py` creates the FastAPI app, enables CORS for `ALLOWED_ORIGINS` and mounts two routers under `/api`.

| Endpoint | Request | Response |
| --- | --- | --- |
| `POST /api/ask` | `{"question", "session_id", "language"}` | `{"answer", "sources": [...]}` |
| `POST /api/transcribe` | Multipart audio file, optional `language` query parameter | `{"text"}` |
| `DELETE /api/session/{session_id}` | none | `{"session_id", "cleared"}` |

`session_id` defaults to `default` and `language` to `en`. `/api/ask` returns 422 for an empty question or an unsupported language, 503 without `GEMINI_API_KEY`, and 504 on timeout. The agent is created once in `dependencies.py` and reused.

Each source has `video_id`, `title`, `start_time`, `end_time` and `text`. `parse_sources()` reads them from the `search_transcripts` output in the agent's intermediate steps. `linkify_answer()` then replaces bare video IDs in the answer with YouTube links at the right second, and escapes all other text, so the backend never passes through HTML from the model.

## Frontend

The widget in `frontend/src/` is plain TypeScript with no framework. `chat-widget.ts` owns state and wires the modules; each other module owns its own DOM.

| Module | Role |
| --- | --- |
| `main.ts`, `widget.ts` | Mount the app; register the `<cero-chat-widget>` custom element for the embeddable bundle |
| `fab.ts` | Floating button with the Cero avatar |
| `panel.ts` | Side panel, language selector, reset |
| `zero-state.ts` | Greeting and three suggestion cards |
| `input-bar.ts` | Text input, send button, voice recording |
| `message-list.ts` | Conversation and source citations |
| `api-client.ts` | Typed fetch wrapper with a 60 second timeout |

A session starts with `crypto.randomUUID()`. Changing the language or resetting the chat asks for confirmation, clears the backend session and starts a new one. The language is kept in `localStorage` under `migrant-archive-lang`. The Vite dev server proxies `/api` to `http://localhost:8000`, and `vite.widget.config.ts` builds the IIFE bundle `cero-widget.iife.js`.

## Voice

The browser records audio with `MediaRecorder` (`audio/webm;codecs=opus`, then `audio/webm`, then `audio/mp4` for Safari) for up to 30 seconds and posts it to `/api/transcribe`. The backend checks the size (25 MB), the language code and that the file is not empty, forwards the bytes to Groq `whisper-large-v3-turbo` without writing to disk, and returns the text, which the widget puts in the input field.

| Status | Cause |
| --- | --- |
| 400 | Empty audio or invalid language |
| 413 | File over 25 MB |
| 422 | No speech detected |
| 429 | Groq rate limit |
| 503 | Service unavailable or authentication failure |
| 504 | Timeout |

## Internationalization

The widget supports EN, ES, CA, FR, PT and DE. `ALLOWED_LANGUAGES` in `backend/api/models.py` is the list the backend accepts. The chosen code reaches the agent prompt through `AskRequest.language` and Groq as a transcription hint.

## Evaluation

`backend/evaluation/qa_dataset.json` has 5 questions, each with a ground-truth answer and expected source keywords. `cache_answers.py` runs the agent once and stores the answers, contexts included, in `eval_cache.json`. `evaluate.py` scores that cache with RAGAS, using Gemini as the judge, so repeated scoring does not call the agent again. All tool outputs count as context, because the agent picks catalog tools for metadata questions and search for content questions.

Scores are between 0 and 1. They vary a little between runs because both the agent and the judge are LLMs. Run of July 2026:

| # | Question | Faithfulness | Answer relevancy | Context precision | Context recall |
| --- | --- | --- | --- | --- | --- |
| 1 | Que videos son de 2024? | 0.83 | 0.66 | 1.00 | 1.00 |
| 2 | De que trata el video Escrituras Otras? | 1.00 | 0.72 | 1.00 | 0.40 |
| 3 | Que dice Safia El Aaddam sobre racismo? | 1.00 | 0.89 | 0.50 | 1.00 |
| 4 | Que es FILMIG? | 1.00 | 0.89 | 1.00 | 0.25 |
| 5 | Busca testimonios de Plataforma Cero sobre migracion | 0.97 | 0.72 | 1.00 | 1.00 |
| | Average | 0.96 | 0.78 | 0.90 | 0.73 |

- Faithfulness is high. The 0.83 on question 1 comes from the agent adding more context than the ground truth, not from invented claims.
- Context recall is the weakest. The low scores on questions 2 and 4 come from ground-truth details, such as the moderator's name and the tour cities, that the retrieved context does not contain.
- Context precision drops to 0.50 on question 3 because the retrieved chunks include other speakers from the same video.

Five questions are a first check, not a benchmark. Next steps are a larger set with more question types and video genres, a test inside the real Plataforma Cero site with the content owner's approval, and a feedback flow for weak answers.
