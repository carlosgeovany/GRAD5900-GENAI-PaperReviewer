# GRAD5900 GenAI Paper Reviewer

A multi-agent manuscript review assistant for pre-submission journal workflows.

It combines specialized reviewers for grammar, style, research validation, and integrated judgment, with optional journal requirement checks, RAGAS evaluation, and OpenAI cost tracking.

## Product Docs

- Full product specification: [PRODUCT_SPEC.md](PRODUCT_SPEC.md)

## What This App Does

1. Ingests manuscripts from `PDF`, `DOCX`, or `TXT`.
2. Runs specialized agents:
   - `Editor` (grammar, clarity, coherence)
   - `Stylistic` (tone, readability, academic style)
   - `Research` (claim support and citation cues)
   - `Judge` (final verdict + prioritized action plan with self-reflection)
3. Ingests journal requirements from a URL or manual text.
4. Scores requirement alignment with heuristic matching.
5. Runs RAGAS-backed research-quality evaluation when configured.
6. Tracks OpenAI token usage and cost estimate.

## Architecture

### High-Level Flow

1. User uploads manuscript and optional journal requirement input.
2. File parser extracts text.
3. Orchestrator builds a plan and executes specialist agents.
4. Requirement matcher and RAGAS evaluator enrich the review.
5. Judge agent synthesizes final critique.
6. Streamlit renders all outputs and telemetry.

### Mermaid: System Architecture

```mermaid
flowchart LR
    U[User] --> UI[Streamlit UI app.py]
    UI --> FP[File Parser utils/file_parser.py]
    UI --> ORCH[Orchestrator agents/orchestrator.py]
    UI --> JR[Journal Scraper + Matcher utils/journal_scraper.py]
    ORCH --> ED[Editor Agent Foundry]
    ORCH --> ST[Stylistic Agent OpenAI]
    ORCH --> RS[Research Agent Foundry]
    ORCH --> JG[Judge Agent Foundry + Self Reflection]
    ORCH --> RG[RAGAS Evaluator utils/ragas_evaluator.py]
    ST --> CT[Cost Tracker utils/cost_tracker.py]
    RG --> CT
    FP --> ORCH
    JR --> ORCH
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
    participant Ragas as RAGAS Evaluator
    participant Judge as Judge Agent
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
    Research-->>Orch: Research feedback
    Orch->>Ragas: Evaluate research response quality
    Ragas-->>Orch: Scores or fallback reason
    Orch->>Judge: Synthesize all outputs + self-critique
    Judge-->>Orch: Final verdict and action plan
    Orch->>Cost: Aggregate token/cost usage
    Orch-->>UI: Plan + outputs + requirements + scores + costs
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
│   ├── ragas_evaluator.py
│   ├── llm_factory.py
│   ├── cost_tracker.py
│   └── text_chunker.py
└── tests/
    ├── test_file_parser.py
    └── test_cost_tracker.py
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

FOUNDRY_BASE_URL=
FOUNDRY_MODEL_EDITOR=phi-4-mini-instruct-openvino-gpu:2
FOUNDRY_MODEL_RESEARCH=Phi-4-mini-reasoning-openvino-gpu:2
FOUNDRY_MODEL_JUDGE=qwen2.5-7b-instruct-openvino-gpu:2

MAX_CHARS_PER_CHUNK=6000
```

Where to put keys locally:

1. Put your OpenAI key in `.env` at project root: `OPENAI_API_KEY=...`
2. If your OpenAI key is tied to a custom endpoint, set `OPENAI_BASE_URL=...`.
3. For Foundry Local, set `FOUNDRY_BASE_URL` and model IDs.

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
3. Click `Run Multi-Agent Review`.
4. Review tabs:
   - `Paper`: extracted text preview
   - `Agent Reviews`: Editor/Stylistic/Research/Judge outputs
   - `Requirements`: scraped/manual requirement matching results
   - `RAGAS`: evaluation metrics + status message
   - `Costs & Plan`: token/cost summary and execution plan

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

## Class Demo Walkthrough

### Demo Script (6-8 minutes)

1. `00:00-00:45` Problem framing:
   - Explain that journal pre-checks are slow and fragmented across grammar, style, and research rigor.
   - Position this app as a single workflow that coordinates specialized AI reviewers.
2. `00:45-01:30` Architecture view:
   - Show the two Mermaid diagrams in this README.
   - Highlight model split: Foundry for `Editor/Research/Judge`, OpenAI for `Stylistic` and optional RAGAS.
3. `01:30-03:00` Live run:
   - Open the app with `streamlit run app.py`.
   - Upload a sample manuscript.
   - Paste journal requirements (or use a URL).
   - Click `Run Multi-Agent Review`.
4. `03:00-05:00` Results tour:
   - `Agent Reviews`: show specialist outputs and Judge final verdict.
   - `Requirements`: show alignment statuses (`Likely aligned`, `Partially aligned`, `Needs attention`).
   - `RAGAS`: explain enabled vs fallback behavior.
   - `Costs & Plan`: show token and cost telemetry.
5. `05:00-06:30` Value and limitations:
   - Value: faster revision cycles and clearer prioritization before submission.
   - Limitation: advisory tool, not a replacement for peer review.

### Suggested Talking Points

1. Why multi-agent beats one-shot prompting for academic review.
2. How self-reflection in the Judge improves final actionability.
3. Why transparent plan + cost telemetry matters in production AI apps.

## Known Limitations

1. Journal scraping relies on page structure; some sites may require manual requirement paste.
2. RAGAS dependencies can be environment-sensitive.
3. Full factual verification of claims still requires human review.
4. Long documents may need chunk-aware orchestration improvements for best quality.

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
