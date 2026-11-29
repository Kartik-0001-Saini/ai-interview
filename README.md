# 🎯 AI Resume Interviewer

A Streamlit application that conducts a strict-but-fair technical interview tailored to your resume using the **free Groq API** (`https://api.groq.com/openai/v1`) via the official `openai` Python SDK, with optional **offline voice answers** powered by local `faster-whisper` (no speech API key required).

## Features

- **Resume Parsing (`pdfplumber` & `python-docx`)**: Upload a `.pdf` or `.docx` resume and extract clean text (including DOCX tables), with error handling for corrupted, encrypted, empty, or image-only files.
- **Free Groq LLM Backend (`openai/gpt-oss-120b`)**: Uses the `openai` SDK pointed at `https://api.groq.com/openai/v1` with `GROQ_API_KEY` loaded from `.env`, automatically listing active models from your Groq account and falling back if a configured model is deprecated.
- **Resilient Single Helper (`call_groq`)**: Handles JSON mode (`response_format={"type": "json_object"}`), retries once on JSON parse failure, and waits a few seconds before retrying once if Groq returns a `429` rate-limit error.
- **Token & Speed Optimization**: Trims resume text to 3,000 words (and keeps evaluation/report prompts compact), generates all 8 questions in one API call (`temperature=0.7`), and streams evaluation feedback (`temperature=0.3`).
- **Local Voice Input (`faster-whisper`)**: Record answers directly in the browser and transcribe locally on CPU (`int8`) with zero API keys, or type answers directly.
- **Final Debrief Report**: Calculates your average score, highlights strengths and weak topics, builds a short actionable study plan, and lets you download the full report as Markdown.

## Project Structure

- `app.py` — Streamlit UI, voice recorder integration, streaming evaluation preview, and session-state flow
- `resume_parser.py` — PDF and DOCX text extraction and validation
- `interviewer.py` — Single `call_groq()` helper, 429 backoff retry, JSON retry-once parsing, and prompt trimming
- `speech_to_text.py` — Local `faster-whisper` audio transcription helper (offline, free)
- `requirements.txt` — Python dependencies
- `.env.example` — Environment variable template for `GROQ_API_KEY`
- `tests/test_app.py` — Unit tests for resume parsing, Groq 429/JSON retries, trimming, and speech-to-text

## Setup & Run Instructions

### 1. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Get a free Groq API key and configure `.env`

1. Visit https://console.groq.com/keys and create a free API key.
2. Copy `.env.example` to `.env`:

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```

**macOS / Linux:**
```bash
cp .env.example .env
```

3. Edit `.env` and add your key:
```env
GROQ_API_KEY=gsk_your_actual_groq_api_key
```

*(Optional)* You can override `GROQ_MODEL` (defaults to `openai/gpt-oss-120b`) or `WHISPER_MODEL` (defaults to `base`) in `.env`.

### 4. Run the Streamlit app

```bash
streamlit run app.py
```

### 5. Run unit tests (optional)

```bash
pip install pytest
pytest
```
