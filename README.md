# Voice Agent

A local text-and-voice AI assistant built with Gradio, Whisper, Ollama, and a simple RAG layer.

## What it does

- Records voice input from the microphone
- Uses Whisper to transcribe audio to text
- Runs a retrieval-augmented generation (RAG) query against local knowledge
- Sends the contextual prompt to an Ollama LLM
- Converts the model answer back to speech and plays it

## Files

- `main.py` — Gradio UI and main app loop
- `audio_handler.py` — Whisper STT and pyttsx3 text-to-speech helper
- `rag_engine.py` — Simple FAISS-based retrieval engine
- `input.wav` — sample audio input file
- `response_audio.wav` — generated audio output file

## Requirements

Install the required Python packages before running the app:

```bash
pip install gradio ollama whisper pyttsx3 speechrecognition faiss-cpu sentence-transformers
```

> Note: `whisper` may require additional dependencies depending on your environment. If you use a Windows machine, ensure the proper audio drivers and Python packages are installed.

## Run the app

From the project folder:

```bash
python main.py
```

Then open the Gradio web UI address shown in the terminal.

## Notes

- The project currently uses `llama3` for Ollama chat output.
- The RAG engine uses `all-MiniLM-L6-v2` for embeddings and FAISS for local vector search.
- The app saves audio responses to `response_audio.wav`.

## Improvements

- Add a `.gitignore` to exclude `venv/`, `__pycache__/`, and generated `.wav` files.
- Add a `requirements.txt` for reproducible installs.
- Add error handling for missing Ollama or audio devices.
