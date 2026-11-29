"""AI Resume Interviewer - Streamlit Application."""

from __future__ import annotations

import hashlib
import html
import re

import streamlit as st

from interviewer import (
    GROQ_MODEL,
    NUM_QUESTIONS,
    InterviewerError,
    compute_average_score,
    evaluate_answer,
    fetch_available_groq_models,
    generate_final_report,
    generate_interview_questions,
    load_groq_api_key,
)
from resume_parser import ResumeParseError, extract_resume_text
from speech_to_text import (
    WHISPER_MODEL_SIZE,
    SpeechToTextError,
    is_whisper_available,
    load_whisper_model,
    transcribe_audio_bytes,
)

st.set_page_config(
    page_title="AI Resume Interviewer",
    page_icon="🎯",
    layout="centered",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 860px;
    }
    .question-card {
        background: rgba(128, 128, 128, 0.08);
        border-left: 4px solid #4F46E5;
        padding: 1.25rem 1.4rem;
        border-radius: 0.6rem;
        margin: 0.75rem 0 1.25rem 0;
    }
    .badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 0.4rem;
        background: rgba(79, 70, 229, 0.14);
        color: #6366F1;
    }
    .badge-topic {
        background: rgba(16, 185, 129, 0.14);
        color: #10B981;
    }
</style>
"""


@st.cache_resource(show_spinner="Loading local faster-whisper speech model...")
def _get_cached_whisper_model(model_size: str):
    """Cache the local faster-whisper model across Streamlit reruns."""
    return load_whisper_model(model_size)


@st.cache_data(ttl=300, show_spinner=False)
def _get_cached_groq_models() -> list[str]:
    """Fetch and cache active chat models from the user's Groq account."""
    return fetch_available_groq_models()


def init_session_state() -> None:
    """Initialize all session state keys used by the interview flow."""
    defaults = {
        "stage": "upload",  # "upload" | "interview" | "report"
        "groq_model": GROQ_MODEL,
        "uploaded_file_sig": None,
        "parse_error": None,
        "resume_filename": "",
        "resume_text": "",
        "candidate_summary": "",
        "questions": [],
        "current_index": 0,
        "evaluations": [],
        "final_report": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_interview(keep_resume: bool = False) -> None:
    """Reset interview progress while optionally retaining the uploaded resume."""
    st.session_state.stage = "upload"
    st.session_state.candidate_summary = ""
    st.session_state.questions = []
    st.session_state.current_index = 0
    st.session_state.evaluations = []
    st.session_state.final_report = None

    for key in list(st.session_state.keys()):
        if str(key).startswith(("answer_input_", "audio_input_", "last_audio_sig_")):
            del st.session_state[key]

    if not keep_resume:
        st.session_state.uploaded_file_sig = None
        st.session_state.parse_error = None
        st.session_state.resume_filename = ""
        st.session_state.resume_text = ""


def _score_band(score: float) -> tuple[str, str]:
    """Return a label and severity status for a 0-10 score."""
    if score >= 8.5:
        return "Outstanding", "success"
    if score >= 7.0:
        return "Strong", "info"
    if score >= 4.5:
        return "Developing", "warning"
    return "Needs Work", "error"


def _check_groq_key() -> bool:
    """Verify GROQ_API_KEY is configured in .env without exposing it."""
    try:
        load_groq_api_key()
        return True
    except InterviewerError as exc:
        st.error(str(exc))
        return False


def _extract_stream_preview(partial_json: str) -> str:
    """Render partial JSON fields as readable live streaming feedback."""
    field_labels = [
        ("what_was_right", "What Was Right"),
        ("what_was_missing", "What Was Missing"),
        ("how_to_improve", "How to Improve"),
        ("ideal_answer", "Ideal Answer"),
    ]
    lines: list[str] = []
    score_match = re.search(r'"score"\s*:\s*(\d+)', partial_json)
    if score_match:
        lines.append(f"**Score:** {score_match.group(1)} / 10")

    for key, label in field_labels:
        match = re.search(rf'"{key}"\s*:\s*"((?:\\.|[^"\\])*)', partial_json)
        if match:
            text = match.group(1).replace('\\"', '"').replace("\\n", "\n")
            if text:
                lines.append(f"**{label}:** {text}")

    return "\n\n".join(lines) if lines else "Streaming evaluation..."


def _render_sidebar() -> None:
    """Render Groq model configuration, STT status, progress, and reset button."""
    with st.sidebar:
        st.header("🎯 AI Resume Interviewer")
        st.caption("Powered by Groq API · Local faster-whisper STT")

        live_models = _get_cached_groq_models()
        if live_models:
            if st.session_state.groq_model not in live_models:
                st.session_state.groq_model = live_models[0]
            st.session_state.groq_model = st.selectbox(
                "Groq Model",
                options=live_models,
                index=live_models.index(st.session_state.groq_model),
                disabled=(st.session_state.stage != "upload"),
                help="Live chat models available on your Groq API key.",
            )
        else:
            st.session_state.groq_model = (
                st.text_input(
                    "Groq Model",
                    value=st.session_state.groq_model,
                    disabled=(st.session_state.stage != "upload"),
                    help=f"Configured via GROQ_MODEL (default: {GROQ_MODEL}).",
                ).strip()
                or GROQ_MODEL
            )

        whisper_ok = is_whisper_available()
        st.caption(
            f"Voice STT (`faster-whisper`): "
            f"{'Ready (offline, free)' if whisper_ok else 'Not installed (typing enabled)'}"
        )

        st.divider()

        if st.session_state.stage == "upload":
            st.markdown("**Status:** Waiting for resume")
        elif st.session_state.stage == "interview":
            answered = len(st.session_state.evaluations)
            total = len(st.session_state.questions)
            st.markdown(f"**Resume:** `{st.session_state.resume_filename}`")
            st.markdown(f"**Progress:** {answered} / {total} answered")
            if answered > 0:
                running_avg = compute_average_score(st.session_state.evaluations)
                st.metric("Running Average", f"{running_avg:.1f} / 10")
        elif st.session_state.stage == "report":
            st.markdown(f"**Resume:** `{st.session_state.resume_filename}`")
            st.markdown("**Status:** Interview complete")

        if st.session_state.stage != "upload":
            st.divider()
            if st.button("Start New Interview", use_container_width=True):
                reset_interview(keep_resume=False)
                st.rerun()


def _render_upload_stage() -> None:
    """Render resume upload, text extraction, validation, and interview launch."""
    st.title("🎯 AI Resume Interviewer")
    st.write(
        "Upload your resume (PDF or DOCX). Groq generates **8 targeted interview "
        "questions** based on your skills, projects, and experience, evaluates each "
        "answer strictly but fairly, and builds a personalized study plan."
    )

    api_ok = _check_groq_key()

    uploaded_file = st.file_uploader(
        "Upload your resume",
        type=["pdf", "docx"],
        accept_multiple_files=False,
        help="Supported formats: text-based PDF or DOCX.",
    )

    if uploaded_file is None:
        st.session_state.uploaded_file_sig = None
        st.session_state.parse_error = None
        st.session_state.resume_filename = ""
        st.session_state.resume_text = ""
        st.info("Upload a `.pdf` or `.docx` resume to begin.")
        return

    file_bytes = uploaded_file.getvalue()
    file_sig = f"{uploaded_file.name}:{len(file_bytes)}"

    if st.session_state.uploaded_file_sig != file_sig:
        st.session_state.uploaded_file_sig = file_sig
        st.session_state.resume_filename = uploaded_file.name
        try:
            extracted = extract_resume_text(uploaded_file.name, file_bytes)
            st.session_state.resume_text = extracted
            st.session_state.parse_error = None
        except ResumeParseError as exc:
            st.session_state.resume_text = ""
            st.session_state.parse_error = str(exc)

    if st.session_state.parse_error:
        st.error(f"Could not process `{uploaded_file.name}`: {st.session_state.parse_error}")
        return

    resume_text = st.session_state.resume_text
    word_count = len(resume_text.split())
    st.success(f"Loaded **{uploaded_file.name}** ({word_count:,} words extracted).")

    with st.expander("Preview extracted resume text"):
        st.text_area(
            "Extracted text",
            value=resume_text,
            height=220,
            disabled=True,
            label_visibility="collapsed",
        )

    if st.button(
        f"Generate {NUM_QUESTIONS} Interview Questions",
        type="primary",
        use_container_width=True,
        disabled=not api_ok,
    ):
        with st.spinner("Generating 8 tailored interview questions via Groq..."):
            try:
                question_set = generate_interview_questions(
                    resume_text=resume_text,
                    model=st.session_state.groq_model,
                )
            except InterviewerError as exc:
                st.error(str(exc))
                return

        st.session_state.candidate_summary = question_set["candidate_summary"]
        st.session_state.questions = question_set["questions"]
        st.session_state.current_index = 0
        st.session_state.evaluations = []
        st.session_state.final_report = None
        st.session_state.stage = "interview"
        st.rerun()


def _render_evaluation_feedback(evaluation: dict) -> None:
    """Display structured JSON evaluation clearly."""
    score = int(evaluation["score"])
    label, status = _score_band(score)

    col1, col2 = st.columns([1, 3])
    with col1:
        st.metric("Score", f"{score} / 10")
    with col2:
        getattr(st, status)(f"**Verdict: {label}** — Strict-but-fair evaluation complete.")

    st.markdown("#### Detailed Feedback")
    st.success(f"**What Was Right**\n\n{evaluation['what_was_right']}")
    st.warning(f"**What Was Missing**\n\n{evaluation['what_was_missing']}")
    st.info(f"**How to Improve**\n\n{evaluation['how_to_improve']}")

    with st.container(border=True):
        st.markdown("**Ideal Answer**")
        st.write(evaluation["ideal_answer"])

    with st.expander("View Raw JSON Evaluation"):
        st.json(evaluation)


def _handle_voice_input(idx: int) -> None:
    """Capture optional microphone audio and transcribe locally via faster-whisper."""
    if not is_whisper_available():
        return

    audio_file = st.audio_input(
        "Optional: Record your answer (transcribed locally via faster-whisper, no API key)",
        key=f"audio_input_{idx}",
    )
    if audio_file is None:
        return

    audio_bytes = audio_file.getvalue()
    audio_sig = hashlib.sha256(audio_bytes).hexdigest()
    sig_key = f"last_audio_sig_{idx}"
    answer_key = f"answer_input_{idx}"

    if st.session_state.get(sig_key) == audio_sig:
        return

    with st.spinner("Transcribing audio locally with faster-whisper..."):
        try:
            whisper_model = _get_cached_whisper_model(WHISPER_MODEL_SIZE)
            transcript = transcribe_audio_bytes(audio_bytes, whisper_model)
        except SpeechToTextError as exc:
            st.warning(str(exc))
            st.session_state[sig_key] = audio_sig
            return

    existing = (st.session_state.get(answer_key) or "").strip()
    st.session_state[answer_key] = (
        f"{existing}\n{transcript}".strip() if existing else transcript
    )
    st.session_state[sig_key] = audio_sig
    st.success("Audio transcribed into the answer box below. Review or edit before submitting.")


def _render_interview_stage() -> None:
    """Render one question at a time, capture typed/voice answer, and stream evaluation."""
    questions = st.session_state.questions
    idx = st.session_state.current_index
    total = len(questions)

    if not questions or idx >= total:
        st.session_state.stage = "report"
        st.rerun()
        return

    current_q = questions[idx]
    st.title("🎯 Technical Interview")

    if st.session_state.candidate_summary:
        st.caption(st.session_state.candidate_summary)

    st.progress(
        (idx + (1 if len(st.session_state.evaluations) > idx else 0)) / total,
        text=f"Question {idx + 1} of {total}",
    )

    st.markdown(
        f"""
        <div class="question-card">
            <div>
                <span class="badge">{html.escape(current_q['category'])}</span>
                <span class="badge badge-topic">{html.escape(current_q['topic'])}</span>
            </div>
            <h3 style="margin-top: 0.7rem; margin-bottom: 0;">{html.escape(current_q['question'])}</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )

    already_evaluated = len(st.session_state.evaluations) > idx

    if not already_evaluated:
        _handle_voice_input(idx)

        answer = st.text_area(
            "Your Answer",
            key=f"answer_input_{idx}",
            height=190,
            placeholder=(
                "Type your answer or record audio above. Include architecture choices, "
                "trade-offs, metrics, or edge cases where relevant..."
            ),
        )

        if st.button("Submit Answer", type="primary", use_container_width=True):
            if not answer or not answer.strip():
                st.warning(
                    "Your answer is empty. Please type or record a response before submitting."
                )
                return

            stream_box = st.empty()

            def on_stream(partial_text: str) -> None:
                stream_box.info(_extract_stream_preview(partial_text))

            with st.spinner("Evaluating your answer with Groq..."):
                try:
                    evaluation = evaluate_answer(
                        resume_text=st.session_state.resume_text,
                        question=current_q,
                        user_answer=answer.strip(),
                        model=st.session_state.groq_model,
                        stream_callback=on_stream,
                    )
                except (InterviewerError, ValueError) as exc:
                    stream_box.empty()
                    st.error(str(exc))
                    return

            stream_box.empty()
            st.session_state.evaluations.append(
                {
                    "question": current_q["question"],
                    "topic": current_q["topic"],
                    "category": current_q["category"],
                    "answer": answer.strip(),
                    "evaluation": evaluation,
                }
            )
            st.rerun()
    else:
        record = st.session_state.evaluations[idx]
        with st.expander("Your Submitted Answer", expanded=False):
            st.write(record["answer"])

        _render_evaluation_feedback(record["evaluation"])

        is_last = idx == total - 1
        next_label = "Finish & View Final Report →" if is_last else "Next Question →"
        if st.button(next_label, type="primary", use_container_width=True):
            if is_last:
                st.session_state.stage = "report"
            else:
                st.session_state.current_index += 1
            st.rerun()


def _build_markdown_report(report: dict, evaluations: list[dict], filename: str) -> str:
    """Format the final interview report as downloadable Markdown."""
    lines = [
        "# AI Resume Interviewer — Final Report",
        f"- **Resume:** {filename}",
        f"- **Average Score:** {report['average_score']:.2f} / 10",
        "",
        "## Strengths",
        *[f"- {item}" for item in report["strengths"]],
        "",
        "## Weak Topics",
        *[f"- {item}" for item in report["weak_topics"]],
        "",
        "## Short Study Plan",
        *[f"{i}. {step}" for i, step in enumerate(report["study_plan"], start=1)],
        "",
        "## Question-by-Question Breakdown",
    ]
    for i, item in enumerate(evaluations, start=1):
        ev = item["evaluation"]
        lines.extend(
            [
                f"### Q{i}. {item['question']}",
                f"- **Category:** {item['category']} | **Topic:** {item['topic']} | **Score:** {ev['score']}/10",
                f"- **Your Answer:** {item['answer']}",
                f"- **What Was Right:** {ev['what_was_right']}",
                f"- **What Was Missing:** {ev['what_was_missing']}",
                f"- **How to Improve:** {ev['how_to_improve']}",
                f"- **Ideal Answer:** {ev['ideal_answer']}",
                "",
            ]
        )
    return "\n".join(lines)


def _render_report_stage() -> None:
    """Render the final performance summary, weak topics, strengths, and study plan."""
    st.title("📊 Final Interview Report")
    evaluations = st.session_state.evaluations

    if not evaluations:
        st.warning("No answered questions found.")
        if st.button("Back to Upload"):
            reset_interview(keep_resume=False)
            st.rerun()
        return

    if st.session_state.final_report is None:
        with st.spinner("Compiling your final performance debrief and study plan..."):
            try:
                st.session_state.final_report = generate_final_report(
                    resume_text=st.session_state.resume_text,
                    evaluations=evaluations,
                    model=st.session_state.groq_model,
                )
            except InterviewerError as exc:
                st.error(str(exc))
                if st.button("Retry Generating Report", type="primary"):
                    st.rerun()
                return

    report = st.session_state.final_report
    avg_score = report["average_score"]
    band_label, _ = _score_band(avg_score)

    col1, col2, col3 = st.columns(3)
    col1.metric("Average Score", f"{avg_score:.2f} / 10")
    col2.metric("Overall Rating", band_label)
    col3.metric("Questions Answered", f"{len(evaluations)} / {len(st.session_state.questions)}")

    st.subheader("Score Breakdown by Question")
    chart_data = {
        f"Q{i}": item["evaluation"]["score"]
        for i, item in enumerate(evaluations, start=1)
    }
    st.bar_chart(chart_data, y_label="Score (0-10)")

    col_left, col_right = st.columns(2)
    with col_left:
        with st.container(border=True):
            st.subheader("✅ Strengths")
            for strength in report["strengths"]:
                st.markdown(f"- {strength}")

    with col_right:
        with st.container(border=True):
            st.subheader("⚠️ Weak Topics")
            for topic in report["weak_topics"]:
                st.markdown(f"- {topic}")

    with st.container(border=True):
        st.subheader("📚 Short Study Plan")
        for idx, step in enumerate(report["study_plan"], start=1):
            st.markdown(f"{idx}. {step}")

    with st.expander("Review All Questions & Evaluations"):
        for idx, item in enumerate(evaluations, start=1):
            ev = item["evaluation"]
            st.markdown(
                f"### Q{idx}: {item['question']} "
                f"(`{item['category']}` · `{item['topic']}` · **{ev['score']}/10**)"
            )
            st.markdown(f"**Your Answer:** {item['answer']}")
            st.markdown(f"**What was right:** {ev['what_was_right']}")
            st.markdown(f"**What was missing:** {ev['what_was_missing']}")
            st.markdown(f"**How to improve:** {ev['how_to_improve']}")
            st.markdown(f"**Ideal answer:** {ev['ideal_answer']}")
            st.divider()

    md_report = _build_markdown_report(
        report, evaluations, st.session_state.resume_filename
    )
    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        st.download_button(
            label="Download Report (Markdown)",
            data=md_report,
            file_name="interview_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with btn_col2:
        if st.button("Start New Interview", type="primary", use_container_width=True):
            reset_interview(keep_resume=False)
            st.rerun()


def main() -> None:
    """Application entry point."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_session_state()
    _render_sidebar()

    stage = st.session_state.stage
    if stage == "upload":
        _render_upload_stage()
    elif stage == "interview":
        _render_interview_stage()
    elif stage == "report":
        _render_report_stage()
    else:
        reset_interview(keep_resume=False)
        st.rerun()


if __name__ == "__main__":
    main()
