# 🎯 AI Resume Interviewer

A Streamlit application that conducts a strict-but-fair technical interview tailored to your resume using Google's Gemini API (`google-genai`).

## Features

- **Resume Parsing (`pdfplumber` & `python-docx`)**: Upload a `.pdf` or `.docx` resume and extract clean text (including DOCX tables), with error handling for corrupted, encrypted, empty, or image-only files.
- **8 Resume-Grounded Questions**: Generates 8 probing questions tailored to your listed **skills**, **projects**, and **experience**.
- **One-by-One Interview Flow**: Presents one question at a time, preserves session state across reruns, and validates against empty answers.
- **Structured JSON Evaluation**: After each answer, evaluates your response strictly but fairly and returns structured JSON:
  ```json
  {
    "score": 0,
    "what_was_right": "...",
    "what_was_missing": "...",
    "how_to_improve": "...",
    "ideal_answer": "..."
  }
  ```
- **Final Debrief Report**: Calculates your average score, highlights strengths and weak topics, builds a short actionable study plan, and lets you download the full report as Markdown.

## Project Structure

- `app.py` — Streamlit UI and session-state interview flow
- `resume_parser.py` — PDF and DOCX text extraction and validation
- `interviewer.py` — Gemini API client, Pydantic schemas, prompts, and scoring logic
- `requirements.txt` — Python dependencies
- `.env.example` — Environment variable template
- `tests/test_app.py` — Unit tests for resume parsing and interview logic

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

### 3. Configure your `.env` file

Copy `.env.example` to `.env` and add your Gemini API key:

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```

**macOS / Linux:**
```bash
cp .env.example .env
```

Edit `.env`:
```env
GEMINI_API_KEY=your_actual_gemini_api_key
```

*(Optional)* You can also set `GEMINI_MODEL` in `.env` (defaults to `gemini-4-hydrogen`, and can also be switched in the sidebar before starting).

### 4. Run the Streamlit app

```bash
streamlit run app.py
```

### 5. Run unit tests (optional)

```bash
pip install pytest
pytest
```
