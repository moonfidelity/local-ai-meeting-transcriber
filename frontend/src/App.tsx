import { useRef, useState } from "react";
import jsPDF from "jspdf";

type ActionItem = { task: string; owner?: string | null };
type Summary = {
  topics?: string[];
  open_points?: string[];
  action_items?: ActionItem[];
};

const CHUNK_MS = 4000;

export function App() {
  const [recording, setRecording] = useState(false);
  const [transcript, setTranscript] = useState("");
  const [language, setLanguage] = useState<string>("");
  const [summary, setSummary] = useState<Summary | null>(null);
  const [summarizing, setSummarizing] = useState(false);
  const [finalizing, setFinalizing] = useState(false);
  const [status, setStatus] = useState<string>("");

  const wsRef = useRef<WebSocket | null>(null);
  const recRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const stoppingRef = useRef(false);

  function finishSession(statusMsg: string) {
    setFinalizing(false);
    setRecording(false);
    setStatus(statusMsg);
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) ws.close();
    wsRef.current = null;
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    recRef.current = null;
    stoppingRef.current = false;
  }

  async function start() {
    stoppingRef.current = false;
    setTranscript("");
    setSummary(null);
    setLanguage("");
    setStatus("connecting...");
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${location.host}/ws/transcribe`);
    wsRef.current = ws;

    ws.onmessage = (ev) => {
      try {
        const data = JSON.parse(ev.data);
        if (data.error) {
          finishSession(`error: ${data.error}`);
          return;
        }
        if (typeof data.final === "string") {
          if (data.final) setTranscript(data.final);
          if (data.language) setLanguage(data.language);
          finishSession(data.warning ? data.warning : "ready");
          return;
        }
        if (data.text) {
          setTranscript((t) => (t ? t + " " : "") + data.text);
          if (data.language) setLanguage(data.language);
        }
      } catch {}
    };
    ws.onerror = () => finishSession("websocket error");
    ws.onclose = () => {
      if (wsRef.current === ws) wsRef.current = null;
    };

    await new Promise<void>((resolve, reject) => {
      ws.onopen = () => resolve();
      setTimeout(() => reject(new Error("ws timeout")), 5000);
    });

    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    streamRef.current = stream;

    setRecording(true);
    setStatus("recording");
    recordOneChunk();
  }

  function recordOneChunk() {
    const stream = streamRef.current;
    const ws = wsRef.current;
    if (!stream || !ws || ws.readyState !== WebSocket.OPEN) return;

    const mime = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
      ? "audio/webm;codecs=opus"
      : "audio/webm";
    const rec = new MediaRecorder(stream, { mimeType: mime });
    recRef.current = rec;
    const chunks: Blob[] = [];
    rec.ondataavailable = (e) => e.data.size > 0 && chunks.push(e.data);
    rec.onstop = async () => {
      const blob = new Blob(chunks, { type: mime });
      const buf = await blob.arrayBuffer();
      if (ws.readyState === WebSocket.OPEN && buf.byteLength > 0) ws.send(buf);
      if (stoppingRef.current) {
        if (ws.readyState === WebSocket.OPEN) ws.send("finalize");
        return;
      }
      if (recRef.current === rec && streamRef.current) recordOneChunk();
    };
    rec.start();
    setTimeout(() => {
      if (rec.state === "recording") rec.stop();
    }, CHUNK_MS);
  }

  function stop() {
    stoppingRef.current = true;
    setRecording(false);
    setFinalizing(true);
    setStatus("finalizing transcript...");

    const rec = recRef.current;
    const ws = wsRef.current;

    if (rec && rec.state === "recording") rec.stop();
    if (!rec && ws && ws.readyState === WebSocket.OPEN) ws.send("finalize");

    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
  }

  async function summarize() {
    if (!transcript.trim()) return;
    setSummarizing(true);
    setStatus("summarizing...");
    try {
      const r = await fetch("/api/summarize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ transcript, language }),
      });
      const data = await r.json();
      setSummary(data);
      setStatus("done");
    } catch (e: any) {
      setStatus("summarize failed: " + e.message);
    } finally {
      setSummarizing(false);
    }
  }

  function exportMarkdown() {
    const md = buildMarkdown(transcript, language, summary);
    // text/plain so the browser displays it inline instead of downloading.
    const url = URL.createObjectURL(new Blob([md], { type: "text/plain" }));
    window.open(url, "_blank", "noopener,noreferrer");
    setTimeout(() => URL.revokeObjectURL(url), 60_000);
  }

  function exportPdf() {
    const md = buildMarkdown(transcript, language, summary);
    const doc = new jsPDF();
    const lines = doc.splitTextToSize(md, 180);
    doc.setFontSize(11);
    doc.text(lines, 14, 18);
    const url = doc.output("bloburl");
    window.open(url, "_blank", "noopener,noreferrer");
  }

  const busy = recording || finalizing || summarizing;
  const s: Summary = summary ?? {};

  return (
    <div className="container">
      <header className="masthead">
        <h1>Meeting Transcriber</h1>
        <p className="tagline">
          Local speech-to-text via faster-whisper, summarized by Ollama (llama3.1:8b). All on-device.
        </p>
      </header>

      <div className="toolbar">
        {!recording ? (
          <button onClick={start} disabled={finalizing}>
            Start recording
          </button>
        ) : (
          <button className="danger" onClick={stop}>
            <span className="rec-dot" />Stop
          </button>
        )}
        <span className="muted">{status}</span>
        <div className="export-group">
          <button className="secondary small" onClick={exportMarkdown} disabled={!transcript || busy}>
            Export .md
          </button>
          <button className="secondary small" onClick={exportPdf} disabled={!transcript || busy}>
            Export .pdf
          </button>
        </div>
      </div>

      <div className="panel transcript-panel">
        <div className="transcript-header">
          <h3>
            Transcript
            {language && <span className="lang-tag">{language}</span>}
            {finalizing && <span className="muted"> (refining...)</span>}
          </h3>
        </div>
        <textarea
          className="transcript"
          value={transcript}
          onChange={(e) => setTranscript(e.target.value)}
          spellCheck={false}
          disabled={busy}
          placeholder="Press Start recording, or paste a transcript here."
        />
      </div>

      <div className="toolbar">
        <button onClick={summarize} disabled={!transcript || busy}>
          {summarizing ? "Summarizing..." : "Summarize"}
        </button>
      </div>

      <div className="cards">
        <div className="card">
          <h3>Topics</h3>
          <SummaryList items={s.topics} />
        </div>
        <div className="card">
          <h3>Open Points</h3>
          <SummaryList items={s.open_points} />
        </div>
        <div className="card">
          <h3>Action Items</h3>
          {s.action_items && s.action_items.length > 0 ? (
            <ul>
              {s.action_items.map((a, i) => (
                <li key={i}>
                  {a.task}{a.owner ? ` — ${a.owner}` : ""}
                </li>
              ))}
            </ul>
          ) : (
            <p className="muted small-muted">—</p>
          )}
        </div>
      </div>
    </div>
  );
}

function SummaryList({ items }: { items?: string[] }) {
  if (!items || items.length === 0) {
    return <p className="muted small-muted">—</p>;
  }
  return (
    <ul>
      {items.map((t, i) => <li key={i}>{t}</li>)}
    </ul>
  );
}

function buildMarkdown(transcript: string, lang: string, s: Summary | null): string {
  let md = `# Meeting\n\n**Language:** ${lang || "?"}\n\n## Transcript\n\n${transcript}\n`;
  if (s) {
    md += `\n## Topics\n` + (s.topics ?? []).map((t) => `- ${t}`).join("\n");
    md += `\n\n## Open Points\n` + (s.open_points ?? []).map((t) => `- ${t}`).join("\n");
    md += `\n\n## Action Items\n` +
      (s.action_items ?? []).map((a) => `- ${a.task}${a.owner ? ` (${a.owner})` : ""}`).join("\n");
  }
  return md;
}

function download(name: string, content: string, mime: string) {
  const url = URL.createObjectURL(new Blob([content], { type: mime }));
  const a = document.createElement("a");
  a.href = url; a.download = name; a.click();
  URL.revokeObjectURL(url);
}
