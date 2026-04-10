from __future__ import annotations

import html
import json
import re
import time
from typing import Dict, List

import streamlit as st

from agents.orchestrator import OrchestratorAgent
from utils.config import AppConfig
from utils.cost_tracker import CostTracker
from utils.file_parser import parse_uploaded_file


st.set_page_config(page_title="Multi-Agent Paper Reviewer", layout="wide")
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
            f"<td style='padding:10px;border:1px solid #ddd;text-align:left'>{requirement}</td>"
            f"<td style='padding:10px;border:1px solid #ddd;text-align:center'>{html.escape(status)}</td>"
            f"<td style='padding:10px;border:1px solid #ddd;text-align:center'>{ratio_pct}</td>"
            "</tr>"
        )

    return (
        "<table style='width:100%;border-collapse:collapse;font-size:0.95rem'>"
        "<thead>"
        "<tr style='background:#f6f7f9'>"
        "<th style='padding:10px;border:1px solid #ddd;text-align:center'>Requirement</th>"
        "<th style='padding:10px;border:1px solid #ddd;text-align:center'>Status</th>"
        "<th style='padding:10px;border:1px solid #ddd;text-align:center'>Coverage Ratio</th>"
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


config = AppConfig()

with st.sidebar:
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

uploaded_file = st.file_uploader("Upload paper", type=["pdf", "docx", "txt"])
journal_url = st.text_input("Journal requirements URL (optional)")
manual_requirements = st.text_area(
    "Or paste journal requirements manually (optional)",
    height=140,
)

run_clicked = st.button("Run Multi-Agent Review", type="primary")

if run_clicked:
    if uploaded_file is None:
        st.error("Please upload a paper first.")
    else:
        thinking_window = st.empty()
        try:
            with thinking_window.container():
                status = st.status("Thinking Model", expanded=True)
                run_start = time.time()
                status.write(f"📄 **Input file:** {uploaded_file.name}")
                status.write("🧠 Building execution flow and initializing agents.")

                parsed = parse_uploaded_file(uploaded_file.name, uploaded_file.getvalue())
                status.write(f"✅ Parsed successfully ({parsed.page_count} pages detected).")

                tracker = CostTracker()
                orchestrator = OrchestratorAgent(config=config, tracker=tracker)
                has_requirements = bool(journal_url.strip() or manual_requirements.strip())
                status.write("**Planned steps:**")
                for idx, plan_step in enumerate(orchestrator.build_plan(has_requirements), start=1):
                    status.write(f"{idx}. {step_label(plan_step.step)}")

                event_count = {"value": 0}
                icon_map = {
                    "in_progress": "⏳",
                    "completed": "✅",
                    "fallback": "⚠️",
                    "skipped": "⏭️",
                }

                def on_progress(event: dict) -> None:
                    event_count["value"] += 1
                    step = step_label(event.get("step", "step"))
                    step_status = event.get("status", "in_progress")
                    note = event.get("note", "")
                    icon = icon_map.get(step_status, "•")
                    status.write(f"{icon} **{step}** ({step_status}): {note}")

                result = orchestrator.run(
                    paper_text=parsed.text,
                    journal_url=journal_url,
                    manual_requirements=manual_requirements,
                    page_count=parsed.page_count,
                    progress_callback=on_progress,
                )

                elapsed = time.time() - run_start
                brief = result.get("paper_brief", {})
                status.write(
                    f"📝 **Paper brief:** {brief.get('title', 'Unknown title')} | "
                    f"topic: {brief.get('topic', 'Unknown')}"
                )
                status.write(f"📊 **RAGAS details:** {result.get('ragas', {})}")
                status.write(f"⏱️ Completed in {elapsed:.1f}s with {event_count['value']} progress events.")
                status.update(label="Thinking complete", state="complete", expanded=True)

            st.session_state["review_result"] = result
            st.session_state["parsed_doc"] = parsed
        except Exception as exc:
            st.exception(exc)

if "review_result" in st.session_state and "parsed_doc" in st.session_state:
    result = st.session_state["review_result"]
    parsed = st.session_state["parsed_doc"]

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Paper", "Review Feedbacks", "Requirements", "Costs & Plan"]
    )

    with tab1:
        st.subheader("Paper Brief")
        st.write(f"File: **{parsed.file_name}** ({parsed.file_type.upper()})")

        brief = result.get("paper_brief", {})
        title = html.escape(str(brief.get("title", "Unknown")))
        topic = html.escape(str(brief.get("topic", "Unknown")))
        pages = int(brief.get("page_count", parsed.page_count))
        keywords = [html.escape(str(k)) for k in brief.get("keywords", [])]

        keywords_html = " ".join(
            [f"<span style='background:#eef3ff;border:1px solid #d5e2ff;border-radius:999px;padding:4px 10px;margin-right:6px'>{k}</span>" for k in keywords]
        ) or "Not available"

        st.markdown(
            (
                "<div style='font-size:1.2rem;line-height:1.8'>"
                f"<div><strong>Title:</strong> {title}</div>"
                f"<div><strong>Topic:</strong> {topic}</div>"
                f"<div><strong>Pages:</strong> {pages}</div>"
                f"<div><strong>Keywords:</strong> {keywords_html}</div>"
                "</div>"
            ),
            unsafe_allow_html=True,
        )

    with tab2:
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

            with st.expander(labels[key], expanded=(key == "stylistic")):
                st.markdown(sectioned_markdown)

    with tab3:
        st.subheader("Journal Requirement Matching")
        req = result.get("requirements", {})
        if req.get("source"):
            st.write(f"Source: **{req['source']}**")
            matches = req.get("match_results", [])
            table_html = render_requirements_table(matches)
            st.markdown(table_html, unsafe_allow_html=True)
        else:
            st.info("No journal requirements were provided.")

    with tab4:
        st.subheader("Cost Tracking")
        costs = result.get("costs", {})
        col1, col2, col3 = st.columns(3)
        col1.metric("API Calls", int(costs.get("calls", 0)))
        col2.metric("Total Tokens", int(costs.get("total_tokens", 0)))
        col3.metric("OpenAI Cost (USD)", f"${costs.get('total_cost_usd', 0.0):.6f}")

        st.markdown("### Execution Plan")
        st.json(result.get("plan", []), expanded=False)

        with st.expander("Raw Result JSON"):
            st.code(json.dumps(result, indent=2), language="json")
