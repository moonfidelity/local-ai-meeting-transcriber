import asyncio
import io
import json
import os
import subprocess
import wave
from typing import List, Optional

import httpx
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .transcriber import Transcriber

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "medium")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE = os.getenv("WHISPER_COMPUTE", "int8")

app = FastAPI(title="Local AI Meeting Transcriber")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

transcriber = Transcriber(
    model_size=WHISPER_MODEL,
    device=WHISPER_DEVICE,
    compute_type=WHISPER_COMPUTE,
)


@app.get("/health")
async def health():
    return {"status": "ok", "whisper_model": WHISPER_MODEL}


class SummarizeRequest(BaseModel):
    transcript: str
    language: Optional[str] = None


SUMMARY_PROMPT = """You analyze meeting transcripts and produce a STRICT JSON object.

Schema:
{
  "topics":       [ "..." ],
  "open_points":  [ "..." ],
  "action_items": [ { "task": "...", "owner": "..." or null } ]
}

HARD RULES:
- Output ONLY the JSON object. No prose, no markdown fences, no commentary.
- Reply in the SAME LANGUAGE as the transcript (English ↔ German).
- Extract content FROM THE TRANSCRIPT. Never invent items.
- If a section has no real content, return an empty array.
- Each item ≤ 12 words.

WHAT EACH FIELD MEANS:
- "topics": concrete subjects discussed. Noun phrases like "Q3 hiring plan", "database migration", "Whisper transcription". NOT meta-labels like "main topics" or "the discussion".
- "open_points": questions explicitly left unanswered, or decisions deferred. If nothing was left open, return [].
- "action_items": concrete tasks that someone needs to do AFTER the meeting. Triggered by phrases like "we need to", "I'll", "let's", "tomorrow we", "by Friday". Include EVERY explicit task, even if it sounds trivial.

WHAT IS NOT AN ACTION ITEM:
- A description of the meeting's own purpose ("we are here to discuss X").
- A description of what THIS TOOL does ("create a summary with action items").
- Something already completed during the meeting.

EXAMPLE
Transcript: "Wir haben über die neue Datenbank-Migration gesprochen. Sarah schreibt die Migration bis Freitag. Wir müssen noch entscheiden, ob wir Postgres oder MySQL nehmen."
Output: {"topics":["Datenbank-Migration"],"open_points":["Postgres vs. MySQL"],"action_items":[{"task":"Migration schreiben","owner":"Sarah"}]}

EXAMPLE
Transcript: "Hello, this tool transcribes meetings locally. Tomorrow we need to eat cheeseburgers. I want to demo how the summary sorts tasks."
Output: {"topics":["local meeting transcription tool"],"open_points":[],"action_items":[{"task":"Eat cheeseburgers tomorrow","owner":null}]}

Now analyze this transcript:
\"\"\"
{transcript}
\"\"\"
"""


@app.post("/summarize")
async def summarize(req: SummarizeRequest):
    prompt = SUMMARY_PROMPT.replace("{transcript}", req.transcript)
    async with httpx.AsyncClient(timeout=600.0) as client:
        r = await client.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "format": "json",
                "options": {"temperature": 0.2},
            },
        )
        r.raise_for_status()
        data = r.json()
    raw = data.get("response", "{}")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = {"topics": [], "open_points": [], "action_items": [], "_raw": raw}
    return parsed


def webm_to_wav_bytes(webm_bytes: bytes) -> bytes:
    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", "pipe:0",
            "-ar", "16000", "-ac", "1",
            "-f", "wav", "pipe:1",
        ],
        input=webm_bytes,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr.decode(errors='ignore')}")
    return proc.stdout


def wav_to_float32(wav_bytes: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        raw = wf.readframes(n)
    if sr != 16000:
        raise ValueError(f"expected 16kHz, got {sr}")
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


@app.websocket("/ws/transcribe")
async def ws_transcribe(ws: WebSocket):
    """
    Streaming protocol:
      Client → server: binary webm/opus chunks (self-contained, ~10s each)
      Server → client: {"text": str, "language": str}      ← per-chunk partial
      Client → server: text "finalize"
      Server → client: {"final": str, "language": str}     ← full-pass cleaned transcript
    """
    await ws.accept()
    audio_chunks: List[np.ndarray] = []

    try:
        while True:
            msg = await ws.receive()

            if msg.get("bytes"):
                webm = msg["bytes"]
                try:
                    wav = await asyncio.to_thread(webm_to_wav_bytes, webm)
                    audio = wav_to_float32(wav)
                except Exception as e:
                    print(f"[ws] chunk decode failed: {e}", flush=True)
                    continue
                audio_chunks.append(audio)
                # Skip silent chunks — keeps the session alive when the user
                # pauses or hasn't started talking yet.
                if float(np.abs(audio).max()) < 0.005:
                    continue
                # Per-chunk auto-detect (no lock) — language is provisional
                # during streaming. The final pass on Stop is authoritative.
                try:
                    text, _lang = await asyncio.to_thread(
                        transcriber.transcribe_array, audio, None
                    )
                except Exception as e:
                    print(f"[ws] chunk transcribe failed: {e}", flush=True)
                    continue
                if text.strip():
                    await ws.send_json({"text": text})

            elif msg.get("text") is not None:
                cmd = msg["text"]
                if cmd == "finalize":
                    if not audio_chunks:
                        await ws.send_json({
                            "final": "",
                            "language": "",
                            "warning": "No audio captured — did you speak into the mic?",
                        })
                        break
                    full = np.concatenate(audio_chunks)
                    if len(full) < 16000 * 0.5 or float(np.abs(full).max()) < 0.005:
                        await ws.send_json({
                            "final": "",
                            "language": "",
                            "warning": "No speech detected.",
                        })
                        break
                    try:
                        # Authoritative language detection on the full audio
                        # (restricted to DE/EN inside transcribe_array). Then
                        # transcribe the whole recording with that language
                        # locked and a higher beam size.
                        text, lang = await asyncio.to_thread(
                            transcriber.transcribe_array,
                            full,
                            None,
                            5,
                        )
                        await ws.send_json({"final": text, "language": lang})
                    except Exception as e:
                        print(f"[ws] final pass exception: {e}", flush=True)
                        await ws.send_json({
                            "final": "",
                            "language": "",
                            "warning": "No speech detected.",
                        })
                    break
                if cmd == "done":
                    break
    except WebSocketDisconnect:
        return

    try:
        await ws.close()
    except Exception:
        pass
