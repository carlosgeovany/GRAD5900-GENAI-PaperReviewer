from __future__ import annotations

import json

import streamlit as st

from agents.orchestrator import OrchestratorAgent
from utils.config import AppConfig
from utils.cost_tracker import CostTracker
from utils.file_parser import parse_uploaded_file, truncate_for_display


st.set_page_config(page_title="Multi-Agent Paper Reviewer", layout="wide")
st.title("Multi-Agent Paper Reviewer")
st.caption(
    "Grammar, style, research validation, and final journal-readiness judgment with token-cost tracking."
)

st.info(
    "Ethics note: This assistant supports editorial and research checks, but it does not replace human peer review."
)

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
        try:
            with st.spinner("Parsing paper..."):
                parsed = parse_uploaded_file(uploaded_file.name, uploaded_file.getvalue())

            with st.spinner("Running agent workflow..."):
                tracker = CostTracker()
                orchestrator = OrchestratorAgent(config=config, tracker=tracker)
                result = orchestrator.run(
                    paper_text=parsed.text,
                    journal_url=journal_url,
                    manual_requirements=manual_requirements,
                )

            st.session_state["review_result"] = result
            st.session_state["parsed_doc"] = parsed
        except Exception as exc:
            st.exception(exc)

if "review_result" in st.session_state and "parsed_doc" in st.session_state:
    result = st.session_state["review_result"]
    parsed = st.session_state["parsed_doc"]

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        ["Paper", "Agent Reviews", "Thinking Model", "Requirements", "RAGAS", "Costs & Plan"]
    )

    with tab1:
        st.subheader("Parsed Paper")
        st.write(f"File: **{parsed.file_name}** ({parsed.file_type.upper()})")
        preview, truncated = truncate_for_display(parsed.text, max_chars=6000)
        st.text_area("Extracted text preview", preview, height=420)
        if truncated:
            st.caption("Preview truncated for display.")

    with tab2:
        st.subheader("Agent Outputs")
        outputs = result.get("outputs", {})
        for key in ["editor", "stylistic", "research"]:
            if key not in outputs:
                continue
            agent = outputs[key]
            with st.expander(f"{agent['agent_name']} - Summary", expanded=(key == "research")):
                st.write(agent["summary"])
                st.markdown("---")
                st.markdown(agent["details"])

    with tab3:
        st.subheader("Thinking Model")
        thinking = result.get("thinking_model", {})
        st.write(thinking.get("summary", "No thinking trace available."))

        steps = thinking.get("steps", [])
        if steps:
            st.dataframe(steps, use_container_width=True)
        else:
            st.info("No step trace available.")

        judge = thinking.get("judge_validation", {})
        if judge:
            with st.expander("Judge Validation Summary", expanded=True):
                st.write(judge.get("summary", ""))
                st.markdown("---")
                st.markdown(judge.get("details", ""))

    with tab4:
        st.subheader("Journal Requirement Matching")
        req = result.get("requirements", {})
        if req.get("source"):
            st.write(f"Source: **{req['source']}**")
            if req.get("text"):
                st.text_area("Extracted requirements", req["text"][:6000], height=220)
            matches = req.get("match_results", [])
            if matches:
                st.dataframe(matches, use_container_width=True)
            else:
                st.warning("No requirement matches were produced.")
        else:
            st.info("No journal requirements were provided.")

    with tab5:
        st.subheader("RAGAS / Research Quality")
        ragas = result.get("ragas", {})
        st.write(f"RAGAS enabled: **{ragas.get('enabled', False)}**")
        st.caption(ragas.get("reason", ""))
        metadata = ragas.get("metadata", {})
        if metadata:
            st.json(metadata)
        st.json(ragas.get("scores", {}))

    with tab6:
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
