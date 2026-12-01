# QUAD

A voice-driven AI assistant with perception and persistent memory.
Speak to it through a microphone; it transcribes, reasons, calls
tools when needed, and answers out loud.

## Status

Work in progress. See *Working* and *Not yet working* below.

### Working
- TODO

### Not yet working
- TODO

## How it works

1. Audio is captured from the microphone and transcribed with Whisper.
2. The transcript goes to Claude with a tool-calling system prompt.
3. The model decides which tools to call: memory read/write, scene
   description, web search, time, shutdown.
4. Relevant past interactions are retrieved from a ChromaDB vector
   store and added to the context.
5. The reply is spoken through the macOS `say` command.
6. A FastAPI dashboard exposes live state.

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
- **Secrets never in source.** Keys are read from the environment
  with `python-dotenv`, so the repository carries no credentials.
- **Subprocess calls use list arguments, never `shell=True`.** No
  shell interprets the spoken text, so its content cannot be executed
  as a command.
- **Exponential backoff with jitter** on API errors, so repeated
  failures do not retry in lockstep.
- **Memory is a vector store, not a transcript.** Retrieval is by
  semantic similarity, so the model gets the relevant handful of past
  interactions rather than the whole history.

## Security

Scanned with Bandit: 4 low-severity findings, none Medium or High.
Full report and assessment in [`docs/bandit.md`](docs/bandit.md).

## Notes

A large portion of this code was written with LLM assistance. Every
part was reviewed and tested by hand, and the design decisions above
are mine.
