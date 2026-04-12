from __future__ import annotations

import html
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import streamlit as st
from langchain_core.messages import HumanMessage, SystemMessage

from agents.orchestrator import OrchestratorAgent
from utils.config import AppConfig
from utils.cost_tracker import CostTracker
from utils.file_parser import parse_uploaded_file
from utils.llm_factory import create_foundry_model, create_openai_model, invoke_with_tracking


COST_HISTORY_PATH = Path(".cost_history.jsonl")


st.set_page_config(page_title="Multi-Agent Paper Reviewer", layout="wide")
THEME_CSS = """
<style>
:root {
    --uconn-navy: #000E2F;
    --uconn-gray: #7C878E;
    --uconn-link: #013ECD;
    --app-bg-1: #F2F4F7;
    --app-bg-2: #E8EBF0;
    --app-surface: #FFFFFF;
    --app-surface-soft: #F6F7F9;
    --app-text: #000E2F;
    --app-text-muted: #5F6E87;
}

html, body, [class*="css"], .stApp {
    font-family: "Gotham", "Proxima Nova", "Montserrat", "Avenir Next", "Segoe UI", sans-serif !important;
}

.stApp {
    color: var(--app-text);
    background:
        radial-gradient(circle at 20% 0%, rgba(124, 135, 142, 0.14), transparent 40%),
        linear-gradient(180deg, var(--app-bg-1) 0%, var(--app-bg-2) 100%);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #ECEFF3 0%, #E2E7EE 100%);
    border-right: 1px solid rgba(124, 135, 142, 0.5);
}

h1, h2, h3, h4, h5, h6, p, label, div, span, li {
    color: var(--app-text);
}

[data-testid="stCaptionContainer"] {
    color: var(--app-text-muted) !important;
}

a, a:visited {
    color: var(--uconn-link) !important;
}

[data-testid="stMarkdownContainer"] a:hover {
    text-decoration: underline;
}

.stButton > button,
[data-testid="baseButton-primary"],
button[kind="primary"] {
    background: #000E2F !important;
    color: #FFFFFF !important;
    border: 1px solid #000E2F !important;
    border-radius: 10px !important;
}

.stButton > button *,
[data-testid="baseButton-primary"] *,
button[kind="primary"] * {
    color: #FFFFFF !important;
}

.stButton > button:hover,
[data-testid="baseButton-primary"]:hover,
button[kind="primary"]:hover {
    background: #013ECD !important;
    border-color: #013ECD !important;
    color: #FFFFFF !important;
    filter: none !important;
}

div[data-testid="stFormSubmitButton"] button {
    background: #000E2F !important;
    border: 1px solid #000E2F !important;
    color: #FFFFFF !important;
}

div[data-testid="stFormSubmitButton"] button:hover,
div[data-testid="stFormSubmitButton"] button:focus,
div[data-testid="stFormSubmitButton"] button:active {
    background: #013ECD !important;
    border-color: #013ECD !important;
    color: #FFFFFF !important;
}

div[data-testid="stFormSubmitButton"] button * {
    color: #FFFFFF !important;
}

[data-testid="stFileUploaderDropzone"] svg {
    color: #FFFFFF !important;
    fill: #FFFFFF !important;
    stroke: #FFFFFF !important;
}

[data-testid="stFileUploaderDropzone"] button {
    background: #000E2F !important;
    border: 1px solid #000E2F !important;
    color: #FFFFFF !important;
}

[data-testid="stFileUploaderDropzone"] button:hover {
    background: #013ECD !important;
    border-color: #013ECD !important;
}

[data-testid="stFileUploaderDropzone"] button * {
    color: #FFFFFF !important;
}

[data-baseweb="input"] > div,
[data-baseweb="textarea"] > div {
    background: #F6F7F9 !important;
    border: 1px solid rgba(124, 135, 142, 0.7) !important;
}

div[data-testid="stChatInput"] [data-baseweb="textarea"] > div,
div[data-testid="stChatInput"] [data-baseweb="input"] > div,
div[data-testid="stChatInput"] textarea,
div[data-testid="stChatInput"] input {
    background: transparent !important;
    border: 1px solid #7C878E !important;
    border-radius: 12px !important;
    color: #000E2F !important;
}

div[data-testid="stChatInput"] button {
    background: #000E2F !important;
    border: 1px solid #000E2F !important;
    color: #FFFFFF !important;
}

div[data-testid="stChatInput"] button:hover {
    background: #013ECD !important;
    border-color: #013ECD !important;
    color: #FFFFFF !important;
}

input, textarea {
    color: var(--app-text) !important;
    caret-color: var(--app-text) !important;
}

div[data-testid="stExpander"] {
    border: 1px solid rgba(124, 135, 142, 0.65);
    border-radius: 12px;
    background: transparent !important;
}

div[data-testid="stExpander"] details,
div[data-testid="stExpander"] summary,
div[data-testid="stExpander"] summary *,
div[data-testid="stExpander"] [data-testid="stMarkdownContainer"],
div[data-testid="stExpander"] [data-testid="stMarkdownContainer"] * {
    color: #000E2F !important;
    background: transparent !important;
}

div[data-testid="stExpander"] summary:hover,
div[data-testid="stExpander"] summary:hover *,
div[data-testid="stExpander"] summary:focus,
div[data-testid="stExpander"] summary:focus *,
div[data-testid="stExpander"] details[open] summary,
div[data-testid="stExpander"] details[open] summary * {
    color: #000E2F !important;
    background: transparent !important;
    text-decoration: none !important;
}

.stCodeBlock, code {
    background: #F1F4F8 !important;
    border: 1px solid rgba(124, 135, 142, 0.5);
}

hr {
    border-color: rgba(124, 135, 142, 0.5) !important;
}
</style>
"""
st.markdown(THEME_CSS, unsafe_allow_html=True)

st.title("Multi-Agent Paper Reviewer")
st.caption(
    "Grammar, style, research validation, and final journal-readiness judgment with token-cost tracking."
)

st.info(
    "Ethics note: This assistant supports editorial and research checks, but it does not replace human peer review."
)


SECTION_ALIASES = {
    "strengths": {"strength", "strengths", "pros", "highlights", "what works", "what is strong"},
    "issues": {"issue", "issues", "concerns", "weaknesses", "gaps", "limitations", "risks"},
    "fixes": {"fix", "fixes", "recommendations", "actionable fixes", "next steps", "improvements"},
}


def load_cost_history() -> List[dict]:
    if not COST_HISTORY_PATH.exists():
        return []

    items: List[dict] = []
    for line in COST_HISTORY_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            items.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return items


def append_cost_history(records: List[dict]) -> None:
    if not records:
        return

    timestamp = datetime.now(timezone.utc).isoformat()
    with COST_HISTORY_PATH.open("a", encoding="utf-8") as f:
        for record in records:
            payload = {"timestamp_utc": timestamp, **record}
            f.write(json.dumps(payload) + "\n")


def summarize_cost_history(items: List[dict]) -> dict:
    calls = len(items)
    prompt_tokens = int(sum(float(item.get("prompt_tokens", 0)) for item in items))
    completion_tokens = int(sum(float(item.get("completion_tokens", 0)) for item in items))
    total_tokens = prompt_tokens + completion_tokens
    total_cost = float(sum(float(item.get("cost_usd", 0.0)) for item in items))

    return {
        "calls": calls,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "total_cost_usd": total_cost,
    }


def normalize_markdown(text: str) -> str:
    if not text:
        return ""

    text = text.replace("\\n", "\n").replace("\\t", "\t")
    lines = []
    for line in text.splitlines():
        line = line.rstrip()
        line = re.sub(r"^\s*[-*]\s+", "- ", line)
        line = re.sub(r"^\s*(#{1,6})\s*", r"\1 ", line)
        lines.append(line)
    return "\n".join(lines).strip()


def strip_title_lines(text: str, paper_title: str) -> str:
    if not text:
        return ""

    title_norm = re.sub(r"\s+", " ", paper_title.strip().lower())
    kept = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            kept.append(raw_line)
            continue

        line_norm = re.sub(r"^[#\-*\d\.)\s:]+", "", line.lower())
        if line.lower().startswith("title:"):
            continue
        if title_norm and line_norm == title_norm:
            continue

        kept.append(raw_line)

    return "\n".join(kept).strip()


def detect_section(line: str) -> str | None:
    normalized = re.sub(r"^[#\-*\d\.)\s]+", "", line.lower()).strip(" :")
    for section, aliases in SECTION_ALIASES.items():
        if normalized in aliases:
            return section
    return None


def to_bullets(lines: List[str], max_items: int = 6) -> List[str]:
    bullets = []
    for line in lines:
        cleaned = re.sub(r"^[#\-*\d\.)\s]+", "", line.strip())
        if cleaned:
            bullets.append(cleaned)
        if len(bullets) >= max_items:
            break
    return bullets


def format_feedback_sections(raw_text: str) -> str:
    sections: Dict[str, List[str]] = {"strengths": [], "issues": [], "fixes": []}
    preamble: List[str] = []
    current = None

    for raw in raw_text.splitlines():
        line = raw.strip()
        if not line:
            continue

        detected = detect_section(line)
        if detected is not None:
            current = detected
            continue

        if current is None:
            preamble.append(line)
        else:
            sections[current].append(line)

    if preamble:
        if not sections["issues"]:
            sections["issues"] = preamble
        elif not sections["strengths"]:
            sections["strengths"] = preamble

    strengths = to_bullets(sections["strengths"]) or ["Not explicitly provided in the response."]
    issues = to_bullets(sections["issues"]) or ["Not explicitly provided in the response."]
    fixes = to_bullets(sections["fixes"]) or ["No concrete fixes listed; review issues and propose actionable revisions."]

    return "\n".join(
        [
            "### Strengths",
            *[f"- {item}" for item in strengths],
            "",
            "### Issues",
            *[f"- {item}" for item in issues],
            "",
            "### Fixes",
            *[f"- {item}" for item in fixes],
        ]
    )


def render_requirements_table(matches: List[dict]) -> str:
    if not matches:
        return "<p>No requirement matches were produced.</p>"

    def status_with_icon(status: str) -> str:
        normalized = status.strip().lower()
        if normalized in {"likely aligned", "partially aligned"}:
            return f"✅ {status.title()}"
        return "⚠️ Needs Attention"

    rows = []
    for row in matches:
        requirement = html.escape(str(row.get("requirement", "")))
        status = status_with_icon(str(row.get("status", "")))
        ratio = row.get("coverage_ratio", 0)
        try:
            ratio_pct = f"{float(ratio) * 100:.0f}%"
        except Exception:
            ratio_pct = "N/A"

        rows.append(
            "<tr>"
            f"<td style='padding:10px;border:1px solid #7C878E;text-align:left;white-space:normal;"
            f"word-break:break-word;max-width:320px;color:#000E2F'>{requirement}</td>"
            f"<td style='padding:10px;border:1px solid #7C878E;text-align:center;color:#000E2F'>{html.escape(status)}</td>"
            f"<td style='padding:10px;border:1px solid #7C878E;text-align:center;color:#000E2F'>{ratio_pct}</td>"
            "</tr>"
        )

    return (
        "<table style='width:100%;border-collapse:separate;border-spacing:0;"
        "border:1px solid #7C878E;border-radius:10px;overflow:hidden;font-size:0.95rem;"
        "color:#000E2F;background:transparent'>"
        "<thead>"
        "<tr>"
        "<th style='padding:10px;border-right:1px solid #7C878E;border-bottom:1px solid #7C878E;"
        "text-align:center;color:#000E2F;background:transparent'>Requirement</th>"
        "<th style='padding:10px;border-right:1px solid #7C878E;border-bottom:1px solid #7C878E;"
        "text-align:center;color:#000E2F;background:transparent'>Status</th>"
        "<th style='padding:10px;border-bottom:1px solid #7C878E;text-align:center;"
        "color:#000E2F;background:transparent'>Coverage Ratio</th>"
        "</tr>"
        "</thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table>"
    )


def step_label(step: str) -> str:
    labels = {
        "editor": "Editor Review",
        "stylistic": "Stylistic Review",
        "research": "Research Validation",
        "requirements": "Requirements Matching",
        "ragas": "RAGAS Evaluation",
        "judge_validation": "Judge Validation",
    }
    return labels.get(step, step.replace("_", " ").title())


def format_elapsed_mm_ss(total_seconds: float) -> str:
    safe_seconds = max(int(total_seconds), 0)
    minutes = safe_seconds // 60
    seconds = safe_seconds % 60
    return f"{minutes}m {seconds}s"


def create_review_chat_model(config: AppConfig):
    foundry_llm = create_foundry_model(config, config.foundry_model_judge, temperature=0.2)
    if foundry_llm is not None:
        return foundry_llm, "foundry", config.foundry_model_judge or "fallback"

    openai_llm = create_openai_model(config, config.openai_model_stylistic, temperature=0.2)
    if openai_llm is not None:
        return openai_llm, "openai", config.openai_model_stylistic or "fallback"

    return None, "", ""


def _build_review_chat_context(result: dict, parsed_doc) -> str:
    brief = result.get("paper_brief", {})
    outputs = result.get("outputs", {})
    requirements = result.get("requirements", {})
    ragas = result.get("ragas", {})

    sections = [
        f"File: {parsed_doc.file_name}",
        f"Title: {brief.get('title', 'Unknown')}",
        f"Topic: {brief.get('topic', 'Unknown')}",
        f"Pages: {brief.get('page_count', parsed_doc.page_count)}",
        "",
        "Editor Feedback:",
        str(outputs.get("editor", {}).get("details", ""))[:2200],
        "",
        "Stylistic Feedback:",
        str(outputs.get("stylistic", {}).get("details", ""))[:2200],
        "",
        "Research Feedback:",
        str(outputs.get("research", {}).get("details", ""))[:2600],
        "",
        f"Requirements Source: {requirements.get('source', 'None')}",
        f"Requirements Matches (first 12): {str(requirements.get('match_results', [])[:12])}",
        f"RAGAS Summary: {str(ragas)[:1200]}",
    ]

    return "\n".join(sections)


def generate_review_chat_response(
    question: str,
    history: List[dict],
    result: dict,
    parsed_doc,
    config: AppConfig,
) -> str:
    llm, provider, model_name = create_review_chat_model(config)
    if llm is None:
        return (
            "No chat model is currently configured. Set Foundry base/model settings or OpenAI settings "
            "to enable follow-up Q&A."
        )

    history_lines = []
    for msg in history[-6:]:
        role = msg.get("role", "user").upper()
        content = str(msg.get("content", "")).strip()
        if content:
            history_lines.append(f"{role}: {content}")

    context_blob = _build_review_chat_context(result, parsed_doc)
    prompt = [
        SystemMessage(
            content=(
                "You are a manuscript review assistant. Answer follow-up questions using the provided review context. "
                "Be concise, practical, and transparent about uncertainty. If asked about plagiarism, provide risk "
                "signals and recommend verification steps; do not assert misconduct as fact."
            )
        ),
        HumanMessage(
            content=(
                "Review context:\n"
                f"{context_blob}\n\n"
                "Recent chat history:\n"
                f"{chr(10).join(history_lines) if history_lines else 'None'}\n\n"
                f"User question:\n{question}"
            )
        ),
    ]

    chat_tracker = CostTracker()
    answer, error = invoke_with_tracking(
        llm=llm,
        prompt=prompt,
        provider=provider,
        model_name=model_name,
        tracker=chat_tracker,
    )
    if chat_tracker.records:
        append_cost_history([record.__dict__ for record in chat_tracker.records])

    if error:
        return f"Could not generate chat response due to model error: {error}"
    return answer.strip() if answer.strip() else "I could not generate a useful response for that question."


config = AppConfig()
history_items = load_cost_history()
history_summary = summarize_cost_history(history_items)

with st.sidebar:
    st.header("Cost Tracking")
    c1, c2 = st.columns(2)
    c1.metric("Calls", history_summary["calls"])
    c2.metric("Total Tokens", history_summary["total_tokens"])
    st.metric("OpenAI Cost (USD)", f"${history_summary['total_cost_usd']:.6f}")

    st.caption(f"Persistent log file: {COST_HISTORY_PATH}")
    st.markdown("---")

    st.header("Model Configuration")
    st.write("Foundry (Editor/Research/Judge)")
    st.code(
        f"BASE_URL set: {'Yes' if bool(config.foundry_base_url) else 'No'}\n"
        f"EDITOR MODEL: {config.foundry_model_editor or '(fallback mode)'}\n"
        f"RESEARCH MODEL: {config.foundry_model_research or '(fallback mode)'}\n"
        f"JUDGE MODEL: {config.foundry_model_judge or '(fallback mode)'}"
    )

    st.write("OpenAI (Stylistic/RAGAS)")
    st.code(
        f"API KEY set: {'Yes' if bool(config.openai_api_key) else 'No'}\n"
        f"BASE_URL set: {'Yes' if bool(config.openai_base_url) else 'No'}\n"
        f"STYLISTIC MODEL: {config.openai_model_stylistic}\n"
        f"RAGAS MODEL: {config.openai_model_ragas}\n"
        f"EMBEDDING MODEL: {config.openai_embedding_model}"
    )

with st.form("review_form", clear_on_submit=False):
    input_col1, input_col2 = st.columns(2)
    with input_col1:
        uploaded_file = st.file_uploader(
            "Upload paper",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=False,
        )
        journal_url = st.text_input("Journal requirements URL (optional)")
    with input_col2:
        manual_requirements = st.text_area(
            "Or paste journal requirements manually (optional)",
            height=178,
        )

    run_clicked = st.form_submit_button("Review Paper", type="primary")

if run_clicked:
    if uploaded_file is None:
        st.error("Please upload a paper first.")
    else:
        thinking_window = st.empty()
        try:
            with thinking_window.container():
                run_start = time.time()
                st.markdown("<div style='font-size:14px;font-weight:600'>Thinking...</div>", unsafe_allow_html=True)
                thinking_box = st.empty()
                recent_steps: List[str] = []

                def render_thinking() -> None:
                    if not recent_steps:
                        thinking_box.markdown(
                            "<div style='font-size:12px;line-height:1.35'>initializing workflow.</div>",
                            unsafe_allow_html=True,
                        )
                        return

                    last_three = recent_steps[-3:]
                    lines = [html.escape(step_text) for step_text in last_three]
                    thinking_box.markdown(
                        "<div style='font-size:12px;line-height:1.35'>"
                        + "<br>".join(lines)
                        + "</div>",
                        unsafe_allow_html=True,
                    )

                recent_steps.append(f"Parsing manuscript {uploaded_file.name}.")
                render_thinking()

                parsed = parse_uploaded_file(uploaded_file.name, uploaded_file.getvalue())
                recent_steps.append(f"Parsed manuscript ({parsed.page_count} pages). Initializing agents.")
                render_thinking()

                tracker = CostTracker()
                orchestrator = OrchestratorAgent(config=config, tracker=tracker)
                has_requirements = bool(journal_url.strip() or manual_requirements.strip())
                plan = orchestrator.build_plan(has_requirements)
                plan_text = "; ".join(f"{idx}. {step_label(s.step)}" for idx, s in enumerate(plan, start=1))
                recent_steps.append(f"Running plan: {plan_text}")
                render_thinking()

                def on_progress(event: dict) -> None:
                    step = step_label(event.get("step", "step"))
                    step_status = event.get("status", "in_progress")
                    note = event.get("note", "")
                    recent_steps.append(f"{step} [{step_status}] - {note}")
                    render_thinking()

                result = orchestrator.run(
                    paper_text=parsed.text,
                    journal_url=journal_url,
                    manual_requirements=manual_requirements,
                    page_count=parsed.page_count,
                    progress_callback=on_progress,
                )

                append_cost_history([record.__dict__ for record in tracker.records])

                elapsed = time.time() - run_start
                brief = result.get("paper_brief", {})
                ragas = result.get("ragas", {})
                recent_steps.append(
                    f"Completed in {elapsed:.1f}s. RAGAS enabled={ragas.get('enabled', False)}. "
                    f"Paper: {brief.get('title', 'Unknown title')}"
                )
                render_thinking()

            st.session_state["review_result"] = result
            st.session_state["parsed_doc"] = parsed
            st.session_state["review_chat_messages"] = []
            st.session_state["review_elapsed_seconds"] = elapsed
            st.rerun()
        except Exception as exc:
            st.exception(exc)

if "review_result" in st.session_state and "parsed_doc" in st.session_state:
    result = st.session_state["review_result"]
    parsed = st.session_state["parsed_doc"]
    elapsed_seconds = float(st.session_state.get("review_elapsed_seconds", 0.0))

    st.markdown(
        f"<div style='font-size:14px'><strong>Worked for {format_elapsed_mm_ss(elapsed_seconds)}</strong></div>",
        unsafe_allow_html=True,
    )

    st.subheader("Paper Brief")
    st.write(f"File: **{parsed.file_name}** ({parsed.file_type.upper()})")

    brief = result.get("paper_brief", {})
    title = html.escape(str(brief.get("title", "Unknown")))
    topic = html.escape(str(brief.get("topic", "Unknown")))
    pages = int(brief.get("page_count", parsed.page_count))
    keywords = [html.escape(str(k)) for k in brief.get("keywords", [])]

    keywords_html = " ".join(
        [
            f"<span style='background:#dbeafe;color:#111827;border:1px solid #93c5fd;"
            f"border-radius:999px;padding:4px 10px;margin-right:6px'>{k}</span>"
            for k in keywords
        ]
    ) or "Not available"

    st.markdown(
        (
            "<div style='font-size:1.2rem;line-height:1.9'>"
            f"<div><strong>Title:</strong> {title}</div>"
            f"<div><strong>Topic:</strong> {topic}</div>"
            f"<div><strong>Pages:</strong> {pages}</div>"
            f"<div><strong>Keywords:</strong> {keywords_html}</div>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.subheader("Review Feedback")
    outputs = result.get("outputs", {})
    paper_title = result.get("paper_brief", {}).get("title", "")
    labels = {
        "editor": "Editor Feedback",
        "stylistic": "Stylistic Feedback",
        "research": "Research Feedback",
    }

    for key in ["editor", "stylistic", "research"]:
        if key not in outputs:
            continue

        agent = outputs[key]
        base_text = agent.get("details", "")
        clean_text = normalize_markdown(strip_title_lines(base_text, paper_title))
        sectioned_markdown = format_feedback_sections(clean_text)

        with st.expander(labels[key], expanded=False):
            st.markdown(sectioned_markdown)

    st.markdown("---")
    st.subheader("Requirements Check")
    req = result.get("requirements", {})
    if req.get("source"):
        st.write(f"Source: **{req['source']}**")
        matches = req.get("match_results", [])
        if matches:
            st.markdown(render_requirements_table(matches), unsafe_allow_html=True)
        else:
            st.info("No requirement matches were produced.")
    else:
        st.info("No journal requirements were provided.")

    st.markdown("---")
    st.subheader("Review Chat")
    st.caption("Ask follow-up questions about the review, claims, citations, novelty, or required revisions.")

    if "review_chat_messages" not in st.session_state:
        st.session_state["review_chat_messages"] = []

    for message in st.session_state["review_chat_messages"]:
        role = message.get("role", "assistant")
        align = "right" if role == "user" else "left"
        safe_content = html.escape(str(message.get("content", ""))).replace("\n", "<br>")
        st.markdown(
            (
                f"<div style='text-align:{align};background:transparent;"
                "padding:2px 0;margin:2px 0;font-size:0.98rem;color:#000E2F'>"
                f"{safe_content}</div>"
            ),
            unsafe_allow_html=True,
        )

    user_question = st.chat_input("Ask a follow-up question about this review...")
    if user_question:
        st.session_state["review_chat_messages"].append({"role": "user", "content": user_question})
        with st.spinner("Generating response..."):
            assistant_response = generate_review_chat_response(
                question=user_question,
                history=st.session_state["review_chat_messages"],
                result=result,
                parsed_doc=parsed,
                config=config,
            )
        st.session_state["review_chat_messages"].append(
            {"role": "assistant", "content": assistant_response}
        )
        st.rerun()
