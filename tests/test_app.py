"""Unit tests for resume_parser and interviewer modules."""

from __future__ import annotations

import io
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from docx import Document

from interviewer import (
    AnswerEvaluation,
    FinalReportInsights,
    InterviewerError,
    InterviewQuestion,
    InterviewQuestionSet,
    compute_average_score,
    evaluate_answer,
    generate_final_report,
    generate_interview_questions,
)
from resume_parser import ResumeParseError, extract_resume_text


def _make_docx_bytes(paragraphs: list[str], table_rows: list[list[str]] | None = None) -> bytes:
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
    q = InterviewQuestion(
        question="How did you scale Kafka consumers?",
        topic="Kafka",
        category="Experience",
    )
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


def test_generate_questions_and_evaluate_with_mocked_gemini(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    mock_questions = InterviewQuestionSet(
        candidate_summary="Backend engineer experienced with Python and distributed systems.",
        questions=[
            InterviewQuestion(
                question=f"Question {i} about your project?",
                topic=f"Topic {i}",
                category=["Skills", "Projects", "Experience"][i % 3],
            )
            for i in range(1, 9)
        ],
    )
    mock_eval = AnswerEvaluation(
        score=7,
        what_was_right="Accurate explanation of partitioning.",
        what_was_missing="Did not discuss consumer lag monitoring or rebalancing.",
        how_to_improve="Add concrete metrics and failure recovery details.",
        ideal_answer="We partitioned by tenant ID, monitored consumer lag, and used DLQs.",
    )
    mock_insights = FinalReportInsights(
        weak_topics=["Consumer lag handling"],
        strengths=["Core Kafka architecture"],
        study_plan=["Review Kafka rebalance protocols and dead-letter queues."],
    )

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        SimpleNamespace(parsed=mock_questions, text=""),
        SimpleNamespace(parsed=mock_eval, text=""),
        SimpleNamespace(parsed=mock_insights, text=""),
    ]

    with patch("interviewer.genai.Client", return_value=mock_client):
        q_set = generate_interview_questions("Python Kafka FastAPI resume content...")
        assert len(q_set.questions) == 8

        ev = evaluate_answer(
            "Python Kafka FastAPI resume content...",
            q_set.questions[0],
            "We used Kafka partitions for throughput.",
        )
        assert ev.score == 7

        report = generate_final_report(
            "Python Kafka FastAPI resume content...",
            [
                {
                    "question": q_set.questions[0].question,
                    "topic": q_set.questions[0].topic,
                    "category": q_set.questions[0].category,
                    "answer": "We used Kafka partitions for throughput.",
                    "evaluation": ev.model_dump(),
                }
            ],
        )
        assert report["average_score"] == 7.0
        assert report["weak_topics"] == ["Consumer lag handling"]


def test_missing_api_key_raises_interviewer_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with patch("interviewer.load_dotenv"):
        with pytest.raises(InterviewerError, match="Missing API key"):
            generate_interview_questions("Some valid resume text here.")
