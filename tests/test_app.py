"""Unit tests for resume_parser, speech_to_text, and Groq interviewer modules."""

from __future__ import annotations

import io
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
from docx import Document
from openai import NotFoundError, RateLimitError

from interviewer import (
    EVALUATION_TEMPERATURE,
    GROQ_BASE_URL,
    MAX_RESUME_WORDS,
    QUESTION_TEMPERATURE,
    InterviewerError,
    call_groq,
    compute_average_score,
    evaluate_answer,
    generate_final_report,
    generate_interview_questions,
)
from resume_parser import ResumeParseError, extract_resume_text
from speech_to_text import SpeechToTextError, transcribe_audio_bytes


def _make_docx_bytes(
    paragraphs: list[str], table_rows: list[list[str]] | None = None
) -> bytes:
    """Create an in-memory DOCX document for testing."""
    doc = Document()
    for text in paragraphs:
        doc.add_paragraph(text)
    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                table.cell(r_idx, c_idx).text = val
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _fake_completion(content: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


def _make_rate_limit_error() -> RateLimitError:
    request = httpx.Request("POST", f"{GROQ_BASE_URL}/chat/completions")
    response = httpx.Response(429, request=request, headers={"retry-after": "1"})
    return RateLimitError("Rate limit exceeded", response=response, body=None)


def test_extract_docx_text_paragraphs_and_tables() -> None:
    docx_bytes = _make_docx_bytes(
        paragraphs=[
            "Jane Doe - Senior Backend Engineer",
            "Experience: Built distributed ingestion pipelines in Python and Kafka.",
        ],
        table_rows=[["Skills", "Python, FastAPI, PostgreSQL, Docker, Kubernetes"]],
    )
    text = extract_resume_text("resume.docx", docx_bytes)
    assert "Jane Doe" in text
    assert "Kafka" in text
    assert "FastAPI" in text


def test_extract_resume_rejects_bad_files() -> None:
    with pytest.raises(ResumeParseError, match="Unsupported file type"):
        extract_resume_text("resume.txt", b"some text")

    with pytest.raises(ResumeParseError, match="empty"):
        extract_resume_text("resume.pdf", b"")

    with pytest.raises(ResumeParseError, match="Could not read the PDF"):
        extract_resume_text("corrupt.pdf", b"not a real pdf")

    with pytest.raises(ResumeParseError, match="Could not open the DOCX"):
        extract_resume_text("corrupt.docx", b"not a real docx")


def test_extract_resume_rejects_too_short_docx() -> None:
    tiny_docx = _make_docx_bytes(["Hi"])
    with pytest.raises(ResumeParseError, match="No readable resume text"):
        extract_resume_text("tiny.docx", tiny_docx)


def test_evaluate_answer_rejects_empty_answer() -> None:
    q = {
        "question": "How did you scale Kafka consumers?",
        "topic": "Kafka",
        "category": "Experience",
    }
    with pytest.raises(ValueError, match="empty"):
        evaluate_answer("resume text", q, "   \n  ")


def test_compute_average_score() -> None:
    evals = [
        {"evaluation": {"score": 8}},
        {"evaluation": {"score": 6}},
        {"evaluation": {"score": 7}},
    ]
    assert compute_average_score(evals) == 7.0
    assert compute_average_score([]) == 0.0


def test_call_groq_retries_once_on_invalid_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")

    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = [
        _fake_completion("not valid json {"),
        _fake_completion('{"ok": true}'),
    ]

    with patch("interviewer.OpenAI", return_value=mock_client) as mock_openai:
        out = call_groq("sys", "usr", json_mode=True)

    assert json.loads(out) == {"ok": True}
    assert mock_client.chat.completions.create.call_count == 2
    assert mock_openai.call_args.kwargs["base_url"] == GROQ_BASE_URL


def test_call_groq_waits_and_retries_once_on_429_then_raises_friendly_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")

    # Case 1: succeeds on retry after 429
    mock_client_recover = MagicMock()
    mock_client_recover.chat.completions.create.side_effect = [
        _make_rate_limit_error(),
        _fake_completion('{"recovered": true}'),
    ]

    with patch("interviewer.OpenAI", return_value=mock_client_recover):
        with patch("interviewer.time.sleep") as mock_sleep:
            out = call_groq("sys", "usr", json_mode=True)

    assert json.loads(out) == {"recovered": True}
    mock_sleep.assert_called_once_with(1.0)

    # Case 2: fails twice with 429 -> friendly error
    mock_client_fail = MagicMock()
    mock_client_fail.chat.completions.create.side_effect = [
        _make_rate_limit_error(),
        _make_rate_limit_error(),
    ]

    with patch("interviewer.OpenAI", return_value=mock_client_fail):
        with patch("interviewer.time.sleep"):
            with pytest.raises(InterviewerError, match="rate limit reached \\(429\\)"):
                call_groq("sys", "usr", json_mode=True)


def test_call_groq_falls_back_on_404_model_not_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")

    request = httpx.Request("POST", f"{GROQ_BASE_URL}/chat/completions")
    not_found = NotFoundError(
        "The model llama-3.3-70b-versatile does not exist",
        response=httpx.Response(404, request=request),
        body=None,
    )

    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = [
        not_found,
        _fake_completion('<think>reasoning</think>\n{"ok": "fallback"}'),
    ]

    with patch("interviewer.OpenAI", return_value=mock_client):
        with patch(
            "interviewer.fetch_available_groq_models",
            return_value=["openai/gpt-oss-120b"],
        ):
            out = call_groq(
                "sys",
                "usr",
                json_mode=True,
                model="llama-3.3-70b-versatile",
            )

    assert json.loads(out) == {"ok": "fallback"}
    assert (
        mock_client.chat.completions.create.call_args_list[1].kwargs["model"]
        == "openai/gpt-oss-120b"
    )


def test_full_interview_flow_word_trimming_temperatures_and_streaming(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")

    questions_payload = {
        "candidate_summary": "Backend engineer experienced in Python and Kafka.",
        "questions": [
            {
                "question": f"Question {i} about your project?",
                "topic": f"Topic {i}",
                "category": ["Skills", "Projects", "Experience"][i % 3],
            }
            for i in range(1, 9)
        ],
    }
    eval_payload = {
        "score": 8,
        "what_was_right": "Clear partitioning explanation.",
        "what_was_missing": "Consumer lag metrics.",
        "how_to_improve": "Mention lag alerts and DLQs.",
        "ideal_answer": "Partition by key, monitor lag, and isolate poison pills via DLQ.",
    }
    report_payload = {
        "weak_topics": ["Consumer lag handling"],
        "strengths": ["Kafka fundamentals"],
        "study_plan": ["Practice DLQ and rebalance patterns."],
    }

    stream_chunks = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content=json.dumps(eval_payload)[:25])
                )
            ]
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content=json.dumps(eval_payload)[25:])
                )
            ]
        ),
    ]

    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = [
        _fake_completion(json.dumps(questions_payload)),
        iter(stream_chunks),
        _fake_completion(json.dumps(report_payload)),
    ]

    long_resume = " ".join(["Python Kafka FastAPI"] * 1500)  # 4500 words > 3000
    streamed_updates: list[str] = []

    with patch("interviewer.OpenAI", return_value=mock_client):
        q_set = generate_interview_questions(long_resume)
        assert len(q_set["questions"]) == 8

        q_call = mock_client.chat.completions.create.call_args_list[0].kwargs
        assert q_call["temperature"] == QUESTION_TEMPERATURE
        assert q_call["response_format"] == {"type": "json_object"}
        assert f"[Resume truncated to {MAX_RESUME_WORDS} words]" in q_call["messages"][1]["content"]

        ev = evaluate_answer(
            long_resume,
            q_set["questions"][0],
            "We partitioned by tenant ID.",
            stream_callback=streamed_updates.append,
        )
        assert ev["score"] == 8
        assert len(streamed_updates) == 2

        ev_call = mock_client.chat.completions.create.call_args_list[1].kwargs
        assert ev_call["temperature"] == EVALUATION_TEMPERATURE
        assert ev_call["stream"] is True

        report = generate_final_report(
            long_resume,
            [
                {
                    "question": q_set["questions"][0]["question"],
                    "topic": q_set["questions"][0]["topic"],
                    "category": q_set["questions"][0]["category"],
                    "answer": "We partitioned by tenant ID.",
                    "evaluation": ev,
                }
            ],
        )
        assert report["average_score"] == 8.0
        assert report["weak_topics"] == ["Consumer lag handling"]


def test_transcribe_audio_bytes_with_mock_whisper() -> None:
    fake_model = MagicMock()
    fake_model.transcribe.return_value = (
        [SimpleNamespace(text=" We used Redis "), SimpleNamespace(text="for caching. ")],
        SimpleNamespace(language="en"),
    )
    assert transcribe_audio_bytes(b"RIFF....", fake_model) == "We used Redis for caching."

    with pytest.raises(SpeechToTextError, match="empty"):
        transcribe_audio_bytes(b"", fake_model)


def test_missing_groq_key_raises_interviewer_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with patch("interviewer.load_dotenv"):
        with pytest.raises(InterviewerError, match="Missing GROQ_API_KEY"):
            generate_interview_questions("Some valid resume text here.")
