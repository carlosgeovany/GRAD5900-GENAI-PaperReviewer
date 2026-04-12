# GRAD5900 GenAI Paper Reviewer

The GRAD5900 GenAI Paper Reviewer is a production-oriented, multi-agent pre-submission assistant for academic manuscripts. It helps researchers move from draft to journal-ready revision by orchestrating specialized AI reviewers for editorial quality, writing style, and research-claim rigor, then consolidating those signals through an internal validation step.

Beyond review quality, the platform is designed for practical submission workflows: it supports journal requirement alignment, optional RAGAS-based evaluation, transparent process tracing through a live thinking model, and OpenAI token/cost visibility for operational control.

## Product Docs

- Full product specification: [PRODUCT_SPEC.md](PRODUCT_SPEC.md)

## What This App Does

1. Ingests manuscripts from `PDF`, `DOCX`, or `TXT`.
2. Runs specialized agents:
   - `Editor` (grammar, clarity, coherence)
   - `Stylistic` (tone, readability, academic style)
   - `Research` (web-backed claim validation, citation existence checks, novelty/overlap risk signal)
   - `Judge` (final verdict + prioritized action plan with self-reflection)
3. Ingests journal requirements from a URL or manual text.
4. For URL inputs, scrapes candidate lines and uses a Foundry LLM filter to keep only actionable requirements.
5. Uses OpenAlex/Crossref evidence snapshots inside the Research agent to flag unsupported claims and suspicious citations.
6. Scores requirement alignment with heuristic matching.
7. Runs RAGAS-backed research-quality evaluation when configured.
8. Supports post-review follow-up chat grounded in the generated review output.
9. Tracks OpenAI token usage and cost estimate.

## Architecture

### High-Level Flow

1. User uploads manuscript and optional journal requirement input.
2. File parser extracts text.
3. Orchestrator builds a plan and executes specialist agents.
4. Journal requirements from URL go through scraper + Foundry cleanup (heading/noise removal).
5. Research agent enriches analysis with OpenAlex/Crossref web validation signals.
6. Requirement matcher and RAGAS evaluator enrich the review.
7. Judge agent synthesizes final critique.
8. Streamlit renders outputs and supports follow-up Q&A chat over review context.

### Mermaid: System Architecture

```mermaid
flowchart LR
    U[User] --> UI[Streamlit UI app.py]
    UI --> FP[File Parser utils/file_parser.py]
    UI --> ORCH[Orchestrator agents/orchestrator.py]
    UI --> JR[Journal Scraper + Foundry Requirement Filter + Matcher utils/journal_scraper.py]
    ORCH --> WR[Web Research Validation utils/web_research.py]
    ORCH --> ED[Editor Agent Foundry]
    ORCH --> ST[Stylistic Agent OpenAI]
    ORCH --> RS[Research Agent Foundry]
    ORCH --> JG[Judge Agent Foundry + Self Reflection]
    ORCH --> RG[RAGAS Evaluator utils/ragas_evaluator.py]
    ST --> CT[Cost Tracker utils/cost_tracker.py]
    RG --> CT
    FP --> ORCH
    JR --> ORCH
    WR --> ORCH
    ED --> ORCH
    ST --> ORCH
    RS --> ORCH
    JG --> UI
    CT --> UI
```

### Mermaid: End-to-End Review Sequence

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit UI
    participant Parser as File Parser
    participant Orch as Orchestrator
    participant Editor as Editor Agent
    participant Style as Stylistic Agent
    participant Research as Research Agent
    participant WebVal as Web Validation (OpenAlex/Crossref)
    participant ReqFilter as Foundry Requirement Filter
    participant Ragas as RAGAS Evaluator
    participant Judge as Judge Agent
    participant Chat as Review Chat
    participant Cost as Cost Tracker

    User->>UI: Upload paper + optional journal input
    UI->>Parser: Parse PDF/DOCX/TXT
    Parser-->>UI: Extracted text
    UI->>Orch: Run review workflow
    Orch->>Editor: Grammar/coherence review
    Editor-->>Orch: Editor feedback
    Orch->>Style: Style/tone review
    Style-->>Orch: Stylistic feedback
    Orch->>Research: Claim/citation validation
    Research->>WebVal: Verify claims/citations/novelty signals
    WebVal-->>Research: Evidence snapshot + risk labels
    Research-->>Orch: Research feedback
    Orch->>ReqFilter: Clean scraped requirements (URL flow)
    ReqFilter-->>Orch: Actionable requirement list
    Orch->>Ragas: Evaluate research response quality
    Ragas-->>Orch: Scores or fallback reason
    Orch->>Judge: Synthesize all outputs + self-critique
    Judge-->>Orch: Final verdict and action plan
    Orch->>Cost: Aggregate token/cost usage
    Orch-->>UI: Plan + outputs + requirements + scores + costs
    User->>Chat: Ask follow-up questions
    Chat-->>User: Context-grounded answers
    UI-->>User: Render tabs and final review
```

### Code Structure

```text
.
├── app.py
├── PRODUCT_SPEC.md
├── README.md
├── requirements.txt
├── agents/
│   ├── base.py
│   ├── editor_agent.py
│   ├── stylistic_agent.py
│   ├── research_agent.py
│   ├── judge_agent.py
│   ├── orchestrator.py
│   └── types.py
├── utils/
│   ├── config.py
│   ├── file_parser.py
│   ├── journal_scraper.py
│   ├── web_research.py
│   ├── ragas_evaluator.py
│   ├── llm_factory.py
│   ├── cost_tracker.py
│   └── __init__.py
└── tests/
    ├── test_file_parser.py
    ├── test_cost_tracker.py
    ├── test_journal_scraper.py
    └── test_web_research.py
```

## Tech Stack

- Python 3.10+
- Streamlit
- LangChain ecosystem (`langchain`, `langchain-openai`, `langchain-community`)
- OpenAI API
- Microsoft Foundry via OpenAI-compatible endpoint
- RAGAS (`ragas`, `datasets`, `pandas`)
- Document parsing (`pymupdf`, `python-docx`)
- Scraping (`requests`, `beautifulsoup4`)

## Prerequisites

1. Python 3.10+ installed.
2. Microsoft Foundry installed locally and available in terminal (`foundry` command).
3. Foundry local model service running, with models available for the three Foundry agents.

Quick check:

```bash
foundry model ls
```

## Setup

### 1. Clone Repository

```bash
git clone https://github.com/carlosgeovany/GRAD5900-GENAI-PaperReviewer.git
cd GRAD5900-GENAI-PaperReviewer
```

### 2. Create Virtual Environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment

Copy `.env.example` to `.env` and set credentials/models:

```env
OPENAI_API_KEY=
OPENAI_BASE_URL=
OPENAI_MODEL_STYLISTIC=gpt-4o-mini
OPENAI_MODEL_FALLBACK=gpt-4o-mini
OPENAI_MODEL_RAGAS=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small

FOUNDRY_BASE_URL=
FOUNDRY_MODEL_EDITOR=phi-4-mini-instruct-openvino-gpu:2
FOUNDRY_MODEL_RESEARCH=Phi-4-mini-reasoning-openvino-gpu:2
FOUNDRY_MODEL_JUDGE=qwen2.5-7b-instruct-openvino-gpu:2
```

Where to put keys locally:

1. Put your OpenAI key in `.env` at project root: `OPENAI_API_KEY=...`
2. If your OpenAI key is tied to a custom endpoint, set `OPENAI_BASE_URL=...`.
3. For Foundry Local, set `FOUNDRY_BASE_URL` and model IDs.
4. For RAGAS, set `OPENAI_MODEL_RAGAS` and `OPENAI_EMBEDDING_MODEL` to models supported by your endpoint.

To view your locally available Foundry models:

```bash
foundry model ls
```

## Run the App

```bash
streamlit run app.py
```

Then open the local URL shown by Streamlit (typically `http://localhost:8501`).

## Usage Guide

1. Upload a manuscript file (`PDF`, `DOCX`, `TXT`).
2. Optionally provide:
   - a journal requirements URL, or
   - manually pasted requirements.
3. Click `Review Paper`.
4. Review results on the single-page output:
   - `Paper Brief`
   - `Review Feedback` (Editor, Stylistic, Research)
   - `Requirements Check`
5. Use `Review Chat` for follow-up questions on claims, citations, novelty, or revision actions.

## App Screenshots

1. Cost Tracking & Model Configuration

![Screenshot 2026-04-10 220514](assets/screenshots/Screenshot%202026-04-10%20220514.png)

2. Upload paper

![Screenshot 2026-04-10 220546](assets/screenshots/Screenshot%202026-04-10%20220546.png)

3. Model Thinking 

![Screenshot 2026-04-10 220641](assets/screenshots/Screenshot%202026-04-10%20220641.png)

4. Paper Review Feedback

![Screenshot 2026-04-10 220724](assets/screenshots/Screenshot%202026-04-10%20220724.png)

## Model Assignment Strategy

Recommended role-based Foundry profile for this project:

1. `Editor` -> `phi-4-mini-instruct-openvino-gpu:2`
2. `Research` -> `Phi-4-mini-reasoning-openvino-gpu:2`
3. `Judge` -> `qwen2.5-7b-instruct-openvino-gpu:2`

Rationale:

1. `Editor` needs clean rewrite quality with low latency.
2. `Research` benefits from stronger reasoning behavior.
3. `Judge` needs stronger synthesis across all specialist outputs.

OpenAI assignment:

1. `Stylistic` -> `OPENAI_MODEL_STYLISTIC` (default `gpt-4o-mini`)
2. Optional RAGAS support uses OpenAI LLM/embeddings when enabled.

Alternative profile if GPU memory is tight:

1. `Editor` -> `phi-3.5-mini-instruct-openvino-gpu:2`
2. `Research` -> `qwen2.5-1.5b-instruct-openvino-gpu:2`
3. `Judge` -> `qwen2.5-1.5b-instruct-openvino-gpu:2`

If API credentials are missing, agents run in deterministic fallback mode so UI and workflow remain usable for development.

## Cost Tracking

OpenAI usage tracking captures:

- prompt tokens
- completion tokens
- total tokens
- estimated USD cost

Foundry calls are currently tracked as usage events with zero direct cost estimate in this version.

## Testing and Verification

### Quick Checks

```bash
python -m compileall app.py agents utils
```

### Unit Tests

```bash
pytest -q
```

If `pytest` is missing locally, install it first:

```bash
pip install pytest
```

### Validation Scenarios

1. Upload a sample manuscript and confirm extracted text is non-empty.
2. Confirm each agent returns output.
3. Confirm Judge output includes synthesized critique.
4. Provide journal requirements and inspect alignment table.
5. Confirm RAGAS panel shows either metrics or explicit fallback reason.
6. Confirm cost panel updates after OpenAI-backed calls.
7. Ask follow-up questions in `Review Chat` and confirm responses are grounded in the latest review context.

## Known Limitations

1. Journal scraping relies on page structure; some sites may require manual requirement paste.
2. Foundry requirement filtering improves signal quality, but you should still quickly verify extracted requirements.
3. Web validation uses public indexes (OpenAlex/Crossref) and provides risk signals, not definitive misconduct judgments.
4. RAGAS dependencies can be environment-sensitive.
5. Full factual verification of claims still requires human review.

## Ethics and Responsible Use

- This tool supports pre-review drafting and editorial quality checks.
- It does not replace human peer review or editorial decisions.
- Users are responsible for final claim validation and citation integrity.

## Roadmap

1. Parallelized agent execution for lower latency.
2. Richer plan-and-execute tooling integration.
3. Citation-grounded retrieval checks.
4. Report export (Markdown/PDF).
5. Multi-run history and comparison dashboard.

## Contribution

1. Create a feature branch.
2. Add/update tests when changing logic.
3. Run compile/test checks.
4. Open a PR with a short summary and validation notes.
