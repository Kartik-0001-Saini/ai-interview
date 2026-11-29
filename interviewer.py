"""LLM client and interview logic using the free Groq API via the OpenAI SDK."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Callable

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AuthenticationError,
    NotFoundError,
    OpenAI,
    RateLimitError,
)

load_dotenv(override=False)

# --- Groq Configuration ---
GROQ_MODEL = os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

PREFERRED_FALLBACK_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]
EXCLUDED_MODEL_SUBSTRINGS = ("whisper", "tts", "orpheus", "guard", "safeguard", "playai")

REQUEST_TIMEOUT = 30.0
RATE_LIMIT_WAIT_SECONDS = 4.0
MAX_RESUME_WORDS = 3000
QUESTION_TEMPERATURE = 0.7
EVALUATION_TEMPERATURE = 0.3
NUM_QUESTIONS = 8

STRICT_INTERVIEWER_SYSTEM_PROMPT = (
    "You are a strict, fair senior technical interviewer. "
    "Ground every question and evaluation in the candidate's resume. "
    "Do not reward buzzwords without specifics, trade-offs, or metrics. "
    "Respond strictly in valid JSON when JSON output is requested."
)


class InterviewerError(Exception):
    """Raised when Groq configuration, API calls, or JSON parsing fail."""


def _trim_resume_words(resume_text: str, max_words: int = MAX_RESUME_WORDS) -> str:
    """Trim resume text to at most max_words to stay fast and save tokens."""
    words = (resume_text or "").split()
    if len(words) <= max_words:
        return " ".join(words)
    trimmed = " ".join(words[:max_words])
    return f"{trimmed}\n[Resume truncated to {max_words} words]"


def _strip_code_fences(raw_text: str) -> str:
    """Remove <think> blocks and markdown code fences around JSON output."""
    text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def fetch_available_groq_models() -> list[str]:
    """Query Groq /models and return available chat-capable model IDs."""
    try:
        api_key = load_groq_api_key()
        client = OpenAI(
            api_key=api_key,
            base_url=GROQ_BASE_URL,
            timeout=10.0,
        )
        response = client.models.list()
    except Exception:
        return []

    chat_models = [
        m.id
        for m in getattr(response, "data", [])
        if getattr(m, "id", None)
        and not any(bad in m.id.lower() for bad in EXCLUDED_MODEL_SUBSTRINGS)
    ]

    # Put preferred production models first while preserving remaining models.
    ordered: list[str] = []
    for preferred in PREFERRED_FALLBACK_MODELS:
        if preferred in chat_models:
            ordered.append(preferred)
    for model_id in sorted(chat_models):
        if model_id not in ordered:
            ordered.append(model_id)
    return ordered


def load_groq_api_key() -> str:
    """Load GROQ_API_KEY from .env / environment variables."""
    load_dotenv(override=False)
    api_key = (os.getenv("GROQ_API_KEY") or "").strip()
    if not api_key:
        raise InterviewerError(
            "Missing GROQ_API_KEY. Add GROQ_API_KEY=your_key_here to a .env file "
            "in the project root and reload the app."
        )
    return api_key


def _friendly_groq_error(exc: Exception) -> str:
    """Map OpenAI SDK exceptions to clear, user-friendly Groq error messages."""
    if isinstance(exc, RateLimitError):
        return (
            "Groq rate limit reached (429). Waited and retried once, but the "
            "limit is still active—please wait a few seconds and try again."
        )
    if isinstance(exc, APITimeoutError):
        return f"Groq request timed out after {int(REQUEST_TIMEOUT)}s. Please retry."
    if isinstance(exc, AuthenticationError):
        return "Groq authentication failed. Verify your GROQ_API_KEY in .env."
    if isinstance(exc, APIConnectionError):
        return "Could not connect to Groq API. Check your internet connection."
    if isinstance(exc, APIError):
        status = getattr(exc, "status_code", None)
        if status == 429:
            return (
                "Groq rate limit reached (429). Waited and retried once, but the "
                "limit is still active—please wait a few seconds and try again."
            )
        return f"Groq API error: {exc.message}"
    return f"Unexpected Groq error: {exc}"


def _is_rate_limit_error(exc: Exception) -> bool:
    """Return True if an exception represents an HTTP 429 rate-limit error."""
    if isinstance(exc, RateLimitError):
        return True
    if isinstance(exc, APIError) and getattr(exc, "status_code", None) == 429:
        return True
    return "429" in str(exc)


def _is_model_not_found_error(exc: Exception) -> bool:
    """Return True if an exception represents an HTTP 404 model_not_found error."""
    if isinstance(exc, NotFoundError):
        return True
    if isinstance(exc, APIError) and getattr(exc, "status_code", None) == 404:
        return True
    return "model_not_found" in str(exc).lower()


def _pick_fallback_model(failed_model: str) -> str | None:
    """Look up an active Groq chat model different from failed_model."""
    available = fetch_available_groq_models()
    for candidate in available:
        if candidate != failed_model:
            return candidate
    return None


def _extract_retry_delay(exc: Exception) -> float:
    """Use Retry-After header when reasonable, otherwise RATE_LIMIT_WAIT_SECONDS."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if headers:
        retry_after = headers.get("retry-after") or headers.get("Retry-After")
        if retry_after is not None:
            try:
                parsed = float(retry_after)
                if 0.5 <= parsed <= 15.0:
                    return parsed
            except (TypeError, ValueError):
                pass
    return RATE_LIMIT_WAIT_SECONDS


def _send_completion(
    client: OpenAI,
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    json_mode: bool,
    temperature: float,
    stream_callback: Callable[[str], None] | None,
) -> str:
    """Execute a single chat completion call (streaming if callback provided)."""
    kwargs: dict[str, Any] = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    if stream_callback is not None:
        kwargs["stream"] = True
        chunks: list[str] = []
        stream = client.chat.completions.create(**kwargs)
        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            piece = getattr(delta, "content", None) if delta else None
            if piece:
                chunks.append(piece)
                stream_callback("".join(chunks))
        return "".join(chunks).strip()

    response = client.chat.completions.create(**kwargs)
    if not response.choices or not response.choices[0].message:
        return ""
    return (response.choices[0].message.content or "").strip()


def call_groq(
    system_prompt: str,
    user_prompt: str,
    json_mode: bool = False,
    temperature: float = EVALUATION_TEMPERATURE,
    model: str | None = None,
    stream_callback: Callable[[str], None] | None = None,
) -> str:
    """Call Groq via the OpenAI SDK with 429 backoff retry and JSON retry-once.

    Args:
        system_prompt: System instruction text.
        user_prompt: User prompt text.
        json_mode: If True, sends response_format={"type": "json_object"},
            parses JSON safely with try/except, and retries once on parse failure.
        temperature: Sampling temperature.
        model: Optional model override (defaults to GROQ_MODEL).
        stream_callback: Optional callback receiving progressive streamed text.
    """
    api_key = load_groq_api_key()
    client = OpenAI(
        api_key=api_key,
        base_url=GROQ_BASE_URL,
        timeout=REQUEST_TIMEOUT,
    )
    resolved_model = (model or GROQ_MODEL).strip() or GROQ_MODEL

    json_attempts_used = 0
    rate_limit_retried = False
    model_fallback_used = False

    while True:
        try:
            raw_output = _send_completion(
                client=client,
                model_name=resolved_model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                json_mode=json_mode,
                temperature=temperature,
                stream_callback=stream_callback if json_attempts_used == 0 else None,
            )
        except (
            RateLimitError,
            NotFoundError,
            APITimeoutError,
            AuthenticationError,
            APIConnectionError,
            APIError,
        ) as exc:
            if _is_rate_limit_error(exc) and not rate_limit_retried:
                rate_limit_retried = True
                time.sleep(_extract_retry_delay(exc))
                continue
            if _is_model_not_found_error(exc) and not model_fallback_used:
                model_fallback_used = True
                fallback_model = _pick_fallback_model(resolved_model)
                if fallback_model:
                    resolved_model = fallback_model
                    continue
            raise InterviewerError(_friendly_groq_error(exc)) from exc
        except Exception as exc:
            raise InterviewerError(f"Groq request failed: {exc}") from exc

        if not raw_output:
            if json_attempts_used == 0:
                json_attempts_used += 1
                continue
            raise InterviewerError("Groq returned an empty response. Please try again.")

        if not json_mode:
            return raw_output

        cleaned_json = _strip_code_fences(raw_output)
        try:
            json.loads(cleaned_json)
            return cleaned_json
        except json.JSONDecodeError as exc:
            if json_attempts_used == 0:
                json_attempts_used += 1
                continue
            raise InterviewerError(
                f"Groq returned invalid JSON after retry ({exc.msg}). Please try again."
            ) from exc


def generate_interview_questions(
    resume_text: str,
    model: str | None = None,
) -> dict[str, Any]:
    """Generate 8 tailored interview questions in a single compact API call."""
    trimmed_resume = _trim_resume_words(resume_text, MAX_RESUME_WORDS)
    if not trimmed_resume:
        raise InterviewerError("Cannot generate questions from an empty resume.")

    user_prompt = (
        f"Create {NUM_QUESTIONS} probing interview questions from this resume covering "
        "Skills, Projects, and Experience (avoid generic fluff).\n"
        "Return JSON:\n"
        '{"candidate_summary": "2-sentence summary", '
        '"questions": [{"question": "...", "topic": "...", '
        '"category": "Skills|Projects|Experience"}]}\n\n'
        f"RESUME:\n{trimmed_resume}"
    )

    raw_json = call_groq(
        system_prompt=STRICT_INTERVIEWER_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        json_mode=True,
        temperature=QUESTION_TEMPERATURE,
        model=model,
    )

    try:
        payload = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise InterviewerError("Failed to parse generated questions JSON.") from exc

    raw_questions = payload.get("questions")
    if not isinstance(raw_questions, list) or len(raw_questions) < NUM_QUESTIONS:
        count = len(raw_questions) if isinstance(raw_questions, list) else 0
        raise InterviewerError(
            f"Expected {NUM_QUESTIONS} questions from Groq, got {count}. Please retry."
        )

    normalized_questions: list[dict[str, str]] = []
    for item in raw_questions[:NUM_QUESTIONS]:
        if not isinstance(item, dict) or not str(item.get("question", "")).strip():
            raise InterviewerError("A generated question was malformed. Please retry.")
        category = str(item.get("category", "Skills")).strip()
        if category not in {"Skills", "Projects", "Experience"}:
            category = "Skills"
        normalized_questions.append(
            {
                "question": str(item["question"]).strip(),
                "topic": str(item.get("topic") or "General").strip(),
                "category": category,
            }
        )

    return {
        "candidate_summary": str(payload.get("candidate_summary") or "").strip(),
        "questions": normalized_questions,
    }


def evaluate_answer(
    resume_text: str,
    question: dict[str, str],
    user_answer: str,
    model: str | None = None,
    stream_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Evaluate a candidate answer strictly but fairly and return structured JSON."""
    cleaned_answer = (user_answer or "").strip()
    if not cleaned_answer:
        raise ValueError("Answer cannot be empty.")

    trimmed_resume = _trim_resume_words(resume_text, max_words=1200)

    user_prompt = (
        "Grade strictly but fairly (0-2 wrong/empty, 3-4 vague, 5-6 partial, "
        "7-8 solid, 9-10 deep & precise).\n"
        "Return JSON with exact keys:\n"
        '{"score": 0, "what_was_right": "...", "what_was_missing": "...", '
        '"how_to_improve": "...", "ideal_answer": "..."}\n\n'
        f"Topic: {question.get('category', 'Skills')} - {question.get('topic', 'General')}\n"
        f"Question: {question['question']}\n"
        f"Answer: {cleaned_answer}\n"
        f"Resume Context: {trimmed_resume}"
    )

    raw_json = call_groq(
        system_prompt=STRICT_INTERVIEWER_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        json_mode=True,
        temperature=EVALUATION_TEMPERATURE,
        model=model,
        stream_callback=stream_callback,
    )

    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise InterviewerError("Failed to parse evaluation JSON.") from exc

    try:
        score = int(round(float(data.get("score", 0))))
    except (TypeError, ValueError):
        score = 0
    score = max(0, min(10, score))

    return {
        "score": score,
        "what_was_right": str(data.get("what_was_right") or "No strengths noted.").strip(),
        "what_was_missing": str(data.get("what_was_missing") or "No gaps noted.").strip(),
        "how_to_improve": str(data.get("how_to_improve") or "Provide deeper specifics.").strip(),
        "ideal_answer": str(data.get("ideal_answer") or "N/A").strip(),
    }


def compute_average_score(evaluations: list[dict[str, Any]]) -> float:
    """Compute the deterministic mean score across evaluated answers."""
    if not evaluations:
        return 0.0
    total = sum(int(item["evaluation"]["score"]) for item in evaluations)
    return round(total / len(evaluations), 2)


def generate_final_report(
    resume_text: str,
    evaluations: list[dict[str, Any]],
    model: str | None = None,
    stream_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Generate the end-of-interview report with deterministic average and LLM insights."""
    if not evaluations:
        raise InterviewerError("No evaluated answers available to build a final report.")

    average_score = compute_average_score(evaluations)
    trimmed_resume = _trim_resume_words(resume_text, max_words=800)

    transcript_lines: list[str] = []
    for idx, item in enumerate(evaluations, start=1):
        ev = item["evaluation"]
        transcript_lines.append(
            f"Q{idx} [{item['category']}/{item['topic']}] ({ev['score']}/10): {item['question']}\n"
            f"Right: {ev['what_was_right']} | Missing: {ev['what_was_missing']}"
        )
    transcript = "\n".join(transcript_lines)

    user_prompt = (
        f"Average Score: {average_score}/10.\n"
        "Return JSON with 3-5 items each for weak_topics & strengths, and 4-6 items for study_plan:\n"
        '{"weak_topics": ["..."], "strengths": ["..."], "study_plan": ["..."]}\n\n'
        f"Resume: {trimmed_resume}\n\n"
        f"Transcript:\n{transcript}"
    )

    raw_json = call_groq(
        system_prompt=STRICT_INTERVIEWER_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        json_mode=True,
        temperature=EVALUATION_TEMPERATURE,
        model=model,
        stream_callback=stream_callback,
    )

    try:
        insights = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise InterviewerError("Failed to parse final report JSON.") from exc

    def _to_str_list(value: Any, fallback: str) -> list[str]:
        if isinstance(value, list):
            items = [str(x).strip() for x in value if str(x).strip()]
            if items:
                return items
        if isinstance(value, str) and value.strip():
            return [value.strip()]
        return [fallback]

    return {
        "average_score": average_score,
        "weak_topics": _to_str_list(
            insights.get("weak_topics"), "Needs deeper coverage across core topics."
        ),
        "strengths": _to_str_list(
            insights.get("strengths"), "Completed all interview questions."
        ),
        "study_plan": _to_str_list(
            insights.get("study_plan"), "Review weak topics and practice concrete examples."
        ),
    }
