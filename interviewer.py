"""Gemini API client, schemas, and strict-but-fair interview logic."""

from __future__ import annotations

import json
import os
from typing import Literal

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

DEFAULT_MODEL = "gemini-4-hydrogen"
AVAILABLE_MODELS = [
    "gemini-4-hydrogen",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
]
NUM_QUESTIONS = 8


class InterviewerError(Exception):
    """Raised when configuration or Gemini API calls fail."""


class InterviewQuestion(BaseModel):
    """Single generated interview question tied to the candidate's resume."""

    question: str = Field(
        description="The interview question tailored to the candidate's resume."
    )
    topic: str = Field(
        description="Specific skill, project, or experience area being tested."
    )
    category: Literal["Skills", "Projects", "Experience"] = Field(
        description="Resume section this question focuses on."
    )


class InterviewQuestionSet(BaseModel):
    """Structured set of 8 tailored interview questions."""

    candidate_summary: str = Field(
        description="Brief 2-sentence summary of the candidate's profile."
    )
    questions: list[InterviewQuestion] = Field(
        description="Exactly 8 interview questions covering skills, projects, and experience."
    )


class AnswerEvaluation(BaseModel):
    """Strict-but-fair JSON evaluation returned after each answer."""

    score: int = Field(
        ge=0,
        le=10,
        description="Integer score from 0 to 10 using strict-but-fair grading.",
    )
    what_was_right: str = Field(
        description="Specific strengths and accurate points in the candidate's answer."
    )
    what_was_missing: str = Field(
        description="Key technical details, edge cases, metrics, or reasoning left out."
    )
    how_to_improve: str = Field(
        description="Concrete, actionable advice to raise this answer to a 9 or 10."
    )
    ideal_answer: str = Field(
        description="Concise model answer demonstrating senior-level clarity and depth."
    )


class FinalReportInsights(BaseModel):
    """Synthesized end-of-interview feedback and study plan."""

    weak_topics: list[str] = Field(
        description="3 to 5 specific topics where the candidate struggled or lacked depth."
    )
    strengths: list[str] = Field(
        description="3 to 5 clear strengths demonstrated during the interview."
    )
    study_plan: list[str] = Field(
        description="4 to 6 actionable, short study plan items prioritized by impact."
    )


STRICT_INTERVIEWER_SYSTEM_PROMPT = """You are a senior technical interviewer conducting a realistic, high-bar interview based strictly on the candidate's resume.
Your demeanor is strict, analytical, and fair:
- Never inflate scores for vague buzzwords, name-dropping, or surface-level summaries.
- Reward concrete reasoning, trade-offs, system/implementation specifics, measurable impact, and honesty about limitations.
- Ground every question and evaluation in what the candidate actually claims on their resume."""


def load_api_key() -> str:
    """Load the Gemini API key from .env / environment variables."""
    load_dotenv(override=False)
    api_key = (
        os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    ).strip()
    if not api_key:
        raise InterviewerError(
            "Missing API key. Add GEMINI_API_KEY=your_key_here to a .env file in "
            "the project root and restart or reload the app."
        )
    return api_key


def get_default_model() -> str:
    """Return the configured Gemini model name from .env or default."""
    load_dotenv(override=False)
    env_model = (os.getenv("GEMINI_MODEL") or "").strip()
    return env_model if env_model else DEFAULT_MODEL


def _create_client() -> genai.Client:
    """Initialize the unified google-genai client with the configured API key."""
    api_key = load_api_key()
    return genai.Client(api_key=api_key)


def _parse_structured_response(response: object, schema: type[BaseModel]) -> BaseModel:
    """Extract a validated Pydantic model from a Gemini generate_content response."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, schema):
        return parsed

    raw_text = (getattr(response, "text", None) or "").strip()
    if not raw_text:
        raise InterviewerError("Gemini returned an empty response. Please try again.")

    try:
        data = json.loads(raw_text)
        return schema.model_validate(data)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise InterviewerError(
            "Gemini returned a response that did not match the expected structure. "
            "Please retry."
        ) from exc


def generate_interview_questions(
    resume_text: str,
    model: str = DEFAULT_MODEL,
) -> InterviewQuestionSet:
    """Generate exactly 8 tailored interview questions from the resume text."""
    if not resume_text or not resume_text.strip():
        raise InterviewerError("Cannot generate questions from an empty resume.")

    prompt = (
        f"Analyze the following resume and generate exactly {NUM_QUESTIONS} probing, "
        "non-generic interview questions grounded in the candidate's listed skills, "
        "projects, and work experience.\n\n"
        "Distribution rules:\n"
        "- Include questions across all three categories: Skills, Projects, and Experience "
        "(only omit a category if the resume completely lacks it, otherwise cover all three).\n"
        "- Ask specific 'how/why/trade-off/failure-mode' questions referencing actual technologies, "
        "projects, or roles from the resume—no generic fluff like 'Tell me about yourself'.\n"
        f"- Return exactly {NUM_QUESTIONS} questions.\n\n"
        f"RESUME TEXT:\n{resume_text}"
    )

    try:
        client = _create_client()
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=STRICT_INTERVIEWER_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=InterviewQuestionSet,
                temperature=0.4,
            ),
        )
        result: InterviewQuestionSet = _parse_structured_response(
            response, InterviewQuestionSet
        )
    except InterviewerError:
        raise
    except Exception as exc:
        raise InterviewerError(f"Failed to generate questions from Gemini: {exc}") from exc

    if len(result.questions) < NUM_QUESTIONS:
        raise InterviewerError(
            f"Expected {NUM_QUESTIONS} questions from Gemini, but received "
            f"{len(result.questions)}. Please retry."
        )

    if len(result.questions) > NUM_QUESTIONS:
        result.questions = result.questions[:NUM_QUESTIONS]

    return result


def evaluate_answer(
    resume_text: str,
    question: InterviewQuestion,
    user_answer: str,
    model: str = DEFAULT_MODEL,
) -> AnswerEvaluation:
    """Evaluate a candidate's answer and return structured JSON feedback."""
    cleaned_answer = (user_answer or "").strip()
    if not cleaned_answer:
        raise ValueError("Answer cannot be empty.")

    prompt = (
        "Evaluate the candidate's interview answer strictly but fairly.\n\n"
        "Scoring Rubric (0-10):\n"
        "- 0-2: Incorrect, evasive, nonsensical, or completely misses the question.\n"
        "- 3-4: Very superficial or buzzword-heavy; lacks technical accuracy or specifics.\n"
        "- 5-6: Partially correct core idea, but misses key trade-offs, depth, or concrete evidence.\n"
        "- 7-8: Solid, accurate answer with good technical reasoning and minor omissions.\n"
        "- 9-10: Exceptional, precise, well-structured answer covering trade-offs, edge cases, and impact.\n\n"
        f"Question Category: {question.category}\n"
        f"Topic: {question.topic}\n"
        f"Question: {question.question}\n\n"
        f"Candidate's Answer:\n{cleaned_answer}\n\n"
        f"Candidate Resume Context (for fact-checking relevance):\n{resume_text[:8000]}"
    )

    try:
        client = _create_client()
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=STRICT_INTERVIEWER_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=AnswerEvaluation,
                temperature=0.2,
            ),
        )
        evaluation: AnswerEvaluation = _parse_structured_response(
            response, AnswerEvaluation
        )
        evaluation.score = max(0, min(10, int(evaluation.score)))
        return evaluation
    except InterviewerError:
        raise
    except Exception as exc:
        raise InterviewerError(f"Failed to evaluate answer with Gemini: {exc}") from exc


def compute_average_score(evaluations: list[dict]) -> float:
    """Compute the deterministic mean score across evaluated answers."""
    if not evaluations:
        return 0.0
    total = sum(int(item["evaluation"]["score"]) for item in evaluations)
    return round(total / len(evaluations), 2)


def generate_final_report(
    resume_text: str,
    evaluations: list[dict],
    model: str = DEFAULT_MODEL,
) -> dict:
    """Generate the end-of-interview report with deterministic average and LLM insights."""
    if not evaluations:
        raise InterviewerError("No evaluated answers available to build a final report.")

    average_score = compute_average_score(evaluations)

    transcript_lines: list[str] = []
    for idx, item in enumerate(evaluations, start=1):
        ev = item["evaluation"]
        transcript_lines.append(
            f"Q{idx} [{item['category']} - {item['topic']}]: {item['question']}\n"
            f"Candidate Answer: {item['answer']}\n"
            f"Score: {ev['score']}/10\n"
            f"What was right: {ev['what_was_right']}\n"
            f"What was missing: {ev['what_was_missing']}\n"
        )
    transcript = "\n---\n".join(transcript_lines)

    prompt = (
        "Based on the complete interview transcript and per-question evaluations below, "
        "produce a strict, realistic final debrief.\n"
        "- Identify specific weak topics evidenced by low scores or missing details.\n"
        "- Identify genuine strengths evidenced by strong answers.\n"
        "- Provide a short, high-impact study plan tailored to close the candidate's exact gaps.\n\n"
        f"Average Score: {average_score}/10\n\n"
        f"Resume Summary Context:\n{resume_text[:5000]}\n\n"
        f"Interview Transcript:\n{transcript}"
    )

    try:
        client = _create_client()
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=STRICT_INTERVIEWER_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=FinalReportInsights,
                temperature=0.3,
            ),
        )
        insights: FinalReportInsights = _parse_structured_response(
            response, FinalReportInsights
        )
    except InterviewerError:
        raise
    except Exception as exc:
        raise InterviewerError(f"Failed to generate final report: {exc}") from exc

    return {
        "average_score": average_score,
        "weak_topics": insights.weak_topics,
        "strengths": insights.strengths,
        "study_plan": insights.study_plan,
    }
