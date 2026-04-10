# Product Specification: Multi-Agent Paper Reviewer

## 1. Product Summary

The Multi-Agent Paper Reviewer is a GenAI-assisted academic manuscript review application designed to improve submission readiness before journal submission. It automates core pre-review checks across grammar, style, research claim quality, and final editorial judgment.

The system uses a multi-agent architecture:
- Microsoft Foundry local/enterprise-hosted models for `Editor`, `Research`, and `Judge` agents.
- OpenAI models for `Stylistic` review and optional RAGAS-backed quality evaluation.

The app is implemented as a Streamlit web interface backed by Python, LangChain-compatible LLM orchestration, and utility modules for parsing, scraping, evaluation, and cost tracking.

## 2. Problem Statement

Researchers spend significant time preparing papers for submission while balancing:
- writing quality,
- journal format constraints,
- evidence/claim consistency,
- and iterative feedback synthesis.

Manual review workflows are slow and fragmented. The product addresses this by centralizing pre-submission checks into one structured, repeatable workflow.

## 3. Goals and Non-Goals

### Goals

1. Ingest manuscript files in `PDF`, `DOCX`, and `TXT` formats.
2. Run specialized review agents for grammar, style, research validation, and judgment.
3. Support journal requirement ingestion from URL scraping or manual text input.
4. Evaluate research review quality with RAGAS (with graceful fallback).
5. Provide OpenAI token/cost observability.
6. Offer a simple UI with transparent, inspectable outputs.

### Non-Goals (Current Version)

1. Not a replacement for human peer review or editorial boards.
2. Not a submission portal to journal systems.
3. Not a guaranteed factual verifier across the entire literature graph.
4. Not a plagiarism detection engine.
5. Not optimized yet for distributed batch processing across many papers.

## 4. Users and Primary Use Cases

### Target Users

- Graduate students preparing first journal submissions.
- Researchers refining manuscripts pre-submission.
- Faculty/lab reviewers performing fast pre-checks.

### Primary Use Cases

1. Upload a manuscript and get agent-specific review outputs.
2. Validate manuscript against journal requirements from a URL.
3. Use integrated final judgment to prioritize revision tasks.
4. Track approximate OpenAI spend from stylistic and optional evaluation calls.

## 5. Scope of Functional Requirements

### FR-1: Document Upload and Parsing

- Accepts `PDF`, `DOCX`, `TXT` file uploads.
- Extracts text content for downstream analysis.
- Rejects unsupported file types.

### FR-2: Multi-Agent Review Pipeline

- `Editor`: grammar, clarity, and coherence suggestions.
- `Stylistic`: tone, readability, and discipline-appropriate style feedback.
- `Research`: claim support and citation adequacy checks.
- `Judge`: integrated final critique with self-reflection loop.

### FR-3: Plan-and-Execute Style Orchestration

- Build an explicit step plan before execution.
- Execute specialist agents and gather outputs.
- Pass specialist outputs into final judge synthesis.

### FR-4: Journal Requirement Ingestion and Matching

- Accept a journal requirements URL and scrape relevant guidance text.
- Accept manually pasted requirement text.
- Produce heuristic requirement alignment status (`Likely aligned`, `Partially aligned`, `Needs attention`).

### FR-5: RAGAS-Backed Quality Scoring

- Attempt RAGAS evaluation on research feedback quality.
- Return heuristic fallback scores when key dependencies or API credentials are unavailable.

### FR-6: Cost Tracking

- Aggregate prompt/completion token usage for OpenAI requests.
- Estimate total OpenAI cost using per-model pricing map.
- Display call count, token totals, and estimated USD cost.

### FR-7: UI Experience

- Single-page Streamlit interface.
- Tabs for parsed paper, agent reviews, requirements, RAGAS metrics, and costs/plan.
- Expose raw result JSON for traceability.

## 6. Non-Functional Requirements

1. **Reliability**: App should run in fallback mode even without API keys.
2. **Transparency**: Intermediate plan and per-agent outputs must be visible.
3. **Extensibility**: Agents/utilities should be modular and replaceable.
4. **Security**: Secrets managed via environment variables, not hardcoded.
5. **Usability**: Setup and local run should be straightforward for students.

## 7. Architecture Overview

### Components

- **UI Layer**: `app.py` (Streamlit)
- **Orchestration Layer**: `agents/orchestrator.py`
- **Agent Layer**:
  - `agents/editor_agent.py`
  - `agents/stylistic_agent.py`
  - `agents/research_agent.py`
  - `agents/judge_agent.py`
- **Core Utilities**:
  - Parsing: `utils/file_parser.py`
  - LLM clients + invocation tracking: `utils/llm_factory.py`
  - Journal ingestion/matching: `utils/journal_scraper.py`
  - Evaluation: `utils/ragas_evaluator.py`
  - Costs: `utils/cost_tracker.py`
  - Config: `utils/config.py`

### Data Flow

1. User uploads paper + optional journal input.
2. File parser extracts manuscript text.
3. Orchestrator builds execution plan.
4. Editor, Stylistic, and Research agents run.
5. Requirement matcher and RAGAS evaluator run.
6. Judge agent performs final critique with self-reflection.
7. UI renders results + costs + execution plan.

## 8. External Dependencies

- `streamlit`
- `langchain`, `langchain-openai`, `langchain-community`, `langchain-experimental`
- `openai`
- `ragas`, `datasets`, `pandas`
- `pymupdf`, `python-docx`
- `requests`, `beautifulsoup4`
- `python-dotenv`, `tiktoken`
- Microsoft Foundry installed locally (CLI/runtime) with local models available

## 9. Environment Configuration

Required/optional environment variables:

- `OPENAI_API_KEY`
- `OPENAI_BASE_URL` (optional custom OpenAI-compatible endpoint)
- `OPENAI_MODEL_STYLISTIC` (default: `gpt-4o-mini`)
- `OPENAI_MODEL_FALLBACK` (default: `gpt-4o-mini`)
- `OPENAI_MODEL_RAGAS` (default: `gpt-4o-mini`)
- `OPENAI_EMBEDDING_MODEL` (default: `text-embedding-3-small`)
- `FOUNDRY_BASE_URL`
- `FOUNDRY_MODEL_EDITOR`
- `FOUNDRY_MODEL_RESEARCH`
- `FOUNDRY_MODEL_JUDGE`
- `MAX_CHARS_PER_CHUNK` (default: `6000`)

Foundry requirement:

1. Foundry must be installed locally.
2. Foundry model service must be running.
3. Required models must be listed/available via `foundry model ls`.

## 10. Workflow Specification

### Standard Review Workflow

1. Upload manuscript.
2. Optionally provide journal URL or manual requirements text.
3. Trigger multi-agent review.
4. Inspect outputs in this order:
   - Research
   - Judge
   - Editor
   - Stylistic
5. Resolve high-priority blockers identified by Judge.
6. Re-run review after edits.

### Recommended Revision Loop

1. Address `Judge` blocking issues first.
2. Apply `Research` evidence/citation corrections.
3. Apply `Editor` grammar and clarity updates.
4. Apply `Stylistic` tone and readability refinements.
5. Re-check requirement alignment and RAGAS/heuristics.

## 11. Acceptance Criteria (Based on Project Plan)

1. **File parsing**: sample PDF/TXT/DOCX produces non-empty extracted text.
2. **Agent execution**: each specialist returns a structured response.
3. **Orchestrator flow**: all outputs appear in final payload and UI.
4. **RAGAS path**: when available, metrics are returned; otherwise graceful fallback reason is returned.
5. **Cost tracking**: OpenAI calls update token/cost summary.
6. **Journal checks**: requirements are ingested and matched with status labels.

## 12. Risks and Mitigations

1. **LLM unavailability / credential issues**
   - Mitigation: deterministic fallback outputs for all agents.
2. **Journal page parsing variability**
   - Mitigation: allow manual requirement text as source of truth.
3. **Large manuscripts and context overflow**
   - Mitigation: configurable chunking utility for staged processing.
4. **Evaluation dependency fragility (RAGAS stack)**
   - Mitigation: heuristic evaluation fallback with explicit reason message.

## 13. Ethics and Safety

1. Tool is advisory, not authoritative peer review.
2. Users should verify factual claims and citations manually.
3. Human oversight is required before submission decisions.
4. Teams should add domain-specific safety policies for sensitive topics.

## 14. Observability and Debugging

- Expose execution plan in output.
- Surface per-agent details and model metadata.
- Show raw consolidated JSON in UI.
- Display RAGAS enablement and fallback reasons.
- Display call count, tokens, and cost estimates.

## 15. Future Enhancements

1. True Plan-and-Execute chain objects for richer planning/tooling.
2. Retrieval-augmented citation verification with external academic sources.
3. Async/parallel agent execution for faster latency.
4. Persistent report export (PDF/Markdown).
5. User accounts and review history.
6. Better chunk-aware long-document orchestration.

## 16. Definition of Done

The feature set is considered done for this version when:

1. App runs locally via Streamlit.
2. Multi-agent workflow executes end-to-end on a sample manuscript.
3. Journal requirement matching, RAGAS/fallback, and cost tracking are visible in UI.
4. Setup and usage are documented clearly in README.
5. Core modules compile without syntax errors.
