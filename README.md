# Local AI Meeting Transcriber

Web app that records your microphone in the browser, transcribes it **locally** with [faster-whisper](https://github.com/SYSTRAN/faster-whisper), and generates a structured summary (topics, open points, action items) via a **local LLM** served by [Ollama](https://github.com/ollama/ollama) ([Llama 3.1 8B](https://ollama.com/library/llama3.1)).

![Screenshot of the app showing a transcript and a structured summary](screenshot.png)

- [x] Mic recording in browser
- [x] Local Whisper transcription
- [x] Structured AI summary: topics / open points / action items
- [x] Auto language detection (DE + EN)
- [x] Streaming transcription (text appears during recording)
- [x] Export result as Markdown or PDF
- [x] Contained inside of Docker Compose
## How to run
Prerequisites: **Docker Desktop**.

Clone this repo.
Open a terminal in this repo and run:
```bash  
docker compose up --build
```  

First run downloads:
- the Whisper `medium` model (~1.5 GB, cached in a Docker volume)
- the Ollama `llama3.1:8b` model (~5 GB), pull it once after the stack is up:
```bash  
docker compose exec ollama ollama pull llama3.1:8b
```  

Then open http://localhost:5173.
## Stack
- **Backend:** FastAPI + faster-whisper, WebSocket streaming endpoint
- **Frontend:** React + Vite + TypeScript, `MediaRecorder` → WebSocket
- **LLM:** [Ollama](https://github.com/ollama/ollama) running [`llama3.1:8b`](https://ollama.com/library/llama3.1) for JSON-structured summarization
- **Orchestration:** Docker Compose (CPU-only)

## Project structure
```  
backend/    FastAPI app, Whisper, Dockerfile  
frontend/   React + Vite app, Dockerfile  
docker-compose.yml  
```

## Why faster-whisper?
- 4x faster than reference `openai-whisper` thanks to the CTranslate2 backend
- Good CPU performance with int8 quantization (no GPU required)
- Built-in automatic language detection
- Built-in VAD filtering (skips silence)
- Pure-Python API (simpler to ship in a FastAPI service than `whisper.cpp`)
### Model choice: `medium`
I tried using the `small` model first, which is fast on CPU but produced noticeable errors on German technical vocabulary. `medium` (~1.5 GB, int8) gives a substantially better German transcript while still running on CPU in reasonable time. You can swap via the `WHISPER_MODEL` env var (`tiny | base | small | medium | large-v3`).
### Live transcription and language detection

I use ~4s chunks that get transcribed independently and pushed to the browser, so the user sees text as they speak.

After ending the recording session, the server concatenates the full audio and re-runs Whisper with a higher beam size to produce a cleaned transcript that replaces the streamed one in the UI. This recovers boundary errors caused by chunking.

The authoritative language detection also happens on this final pass (restricted to DE / EN), so brief or ambiguous opening chunks can no longer mislead the rest of the session. The detected language is then passed to the Ollama summarization prompt so the response is in the same language as the speech.

