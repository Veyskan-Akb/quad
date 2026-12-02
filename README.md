# QUAD

A voice-driven AI assistant with perception and persistent memory.
Speak to it through a microphone; it transcribes, reasons, calls
tools when needed, and answers out loud.

## Current status

Work in progress, built and maintained by one person.

**Working**
- Voice conversation — speak into the mic, get a spoken reply back
  (Whisper for speech-to-text, macOS `say` for text-to-speech)
- Natural turn-taking — silence detection ends your turn, and the
  assistant does not transcribe its own voice
- Long-term memory — stores, retrieves, edits, deletes and summarizes
  facts across sessions, persisted in ChromaDB between runs
- Web search — live lookups for current information via Tavily
- Time awareness, garbled-input filtering, and conversation logging
  to timestamped files

**Partially working**
- Vision — the camera opens and object detection runs, but detected
  objects are not yet fed into the assistant's responses reliably
- Dashboard — the live web UI exists but is unfinished

**Not started**
- Voice interrupt (saying "stop" mid-response)
- Physical / simulation layer (ROS 2 + Webots)

## How it works

1. Audio is captured from the microphone; silence detection marks the
   end of the user's turn.
2. The utterance is transcribed with Whisper.
3. The transcript goes to Claude with a tool-calling system prompt.
4. The model decides which tools to call: memory read/write, scene
   description, web search, time, shutdown.
5. Relevant past interactions are retrieved from a ChromaDB vector
   store and added to the context.
6. The reply is spoken through the macOS `say` command.
7. A FastAPI dashboard exposes live state.

## Stack

Whisper (speech-to-text) · Claude API (reasoning and tool calling) ·
ChromaDB (vector memory) · YOLOv8 via Ultralytics (object detection) ·
Tavily (web search) · FastAPI + Uvicorn (dashboard) · macOS `say` (TTS)

## Setup

Requires Python 3.11+, macOS (uses the `say` binary), and ffmpeg
for Whisper:

    brew install ffmpeg

    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

Copy `.env.example` to `.env` and fill in your keys:

    cp .env.example .env

The YOLO weights (`yolov8n.pt`) download automatically on first run.

    python main.py

## Design decisions

- **All configuration in one module.** `shared_core/config.py` holds
  every setting, including the system prompt. Changing the model or a
  threshold is a one-line edit in one place.
- **Secrets never in source.** Keys are read from the environment with
  `python-dotenv`, so the repository carries no credentials.
- **The assistant must not hear itself.** A voice loop that transcribes
  its own output talks to itself forever, so capture is gated around
  playback and short, garbled transcripts are discarded rather than
  sent to the model.
- **Subprocess calls use list arguments, never `shell=True`.** No shell
  interprets the spoken text, so its content cannot be executed as a
  command.
- **Exponential backoff with jitter** on API errors, so repeated
  failures do not retry in lockstep.
- **Memory is a vector store, not a transcript.** Retrieval is by
  semantic similarity, so the model receives the relevant handful of
  past interactions rather than the whole history.

## Security

Scanned with Bandit: 4 low-severity findings, none Medium or High.
Full report and assessment in [`docs/bandit.md`](docs/bandit.md).

## Notes

A large portion of this code was written with LLM assistance. Every
part was reviewed and tested by hand, and the design decisions above
are mine.
