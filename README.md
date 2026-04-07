# EpistemicGate

**Middleware framework for detecting and resolving belief contradictions in multi-agent LLM pipelines.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

## The Problem

When multiple LLM agents collaborate on a task, they often develop **incompatible beliefs** about shared context:

- Agent A assumes the output format is JSON
- Agent B assumes it's plain text
- Agent C inherits A's work but uses B's assumptions

These "epistemic contradictions" cascade silently through the pipeline, causing failures that are hard to diagnose.

## The Solution

EpistemicGate intercepts agent-to-agent handoffs, detects belief contradictions in real-time, and injects reconciliation messages before they cause failures.

```
Agent A → [EpistemicGate] → Agent B → [EpistemicGate] → Agent C
              ↓                            ↓
         Detect: A thinks JSON         Detect: B thinks text
         B thinks text                 C inherits both
              ↓                            ↓
         Inject: "Clarify format"      Inject: "Resolve conflict"
```

## Architecture

```
EpistemicGate/
├── schemas/           # Pydantic models for beliefs, contradictions, runs
├── config/            # Settings and environment configuration
├── extraction/        # LLM-based belief extraction from agent messages
├── epistemicgate/     # Core contradiction detection (BeliefDiff)
├── pipeline/          # Multi-agent task runner with data collection
├── scripts/           # CLI tools for data collection
└── data/              # SQLite database for experiment runs
```

## Quick Start

### 1. Clone and Install

```bash
git clone https://github.com/rahul2006malik/EpistemicGate.git
cd EpistemicGate
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac
pip install -r requirements.txt
```

### 2. Configure API Keys

Copy the example config and add your API keys:

```bash
cp .env.example .env
# Edit .env with your Ollama Cloud API keys
```

Required in `.env`:
```
OLLAMA_KEY_1=your_key_here
OLLAMA_KEY_2=your_key_here  # Optional: for rate limit rotation
OLLAMA_HOST=https://ollama.com
OLLAMA_MODEL=gpt-oss:120b-cloud
```

### 3. Collect Baseline Data

```bash
python scripts/collect_data.py --baseline --max 50
```

This runs 30 tasks × 3 agent configurations (3/5/7 agents) and records:
- Agent outputs at each step
- Extracted beliefs
- Detected contradictions
- Success/failure outcomes

### 4. Check Progress

```bash
python scripts/collect_data.py --status
```

## How It Works

### Belief Extraction

After each agent produces output, EpistemicGate extracts four belief dimensions:

| Dimension | What It Captures |
|-----------|------------------|
| **Task Understanding** | What the agent thinks it's building |
| **Format Assumption** | Expected input/output formats |
| **Dependency Assumption** | What external resources are needed |
| **State Assumption** | What the agent believes is already done |

### Contradiction Detection

The `BeliefDiff` engine compares consecutive agent beliefs using:

1. **Lexical Overlap** — Jaccard similarity on tokenized text
2. **Semantic Similarity** — Cosine similarity via sentence-transformers

When both scores fall below thresholds, a contradiction is flagged with severity (HIGH/MEDIUM/LOW).

### Intervention (Phase 3)

Once enough data is collected (~200+ runs), EpistemicGate will:

1. Train an XGBoost classifier to predict "lethal" contradictions (those causing failures)
2. Generate reconciliation messages to inject between agents
3. Run A/B tests comparing baseline vs. intervention

## Project Phases

| Phase | Status | Description |
|-------|--------|-------------|
| **1. Data Collection** | ✅ Active | Collect baseline runs without intervention |
| **2. Analysis** | 🔜 Pending | Analyze contradiction patterns, train classifier |
| **3. Intervention** | 🔜 Pending | Build and test reconciliation system |
| **4. Backend** | 🔜 Pending | FastAPI server for real-time monitoring |
| **5. Frontend** | 🔜 Pending | React dashboard for visualization |

## Data Collection Progress

Target: 180 combinations (30 tasks × 3 configs × 2 modes)

Check current progress:
```bash
python scripts/collect_data.py --status
```

## Configuration

Key settings in `.env`:

| Setting | Default | Description |
|---------|---------|-------------|
| `MAX_RUNS_PER_SESSION` | 50 | Limit runs per collection session |
| `CHECKPOINT_INTERVAL` | 10 | Save progress every N runs |
| `LEXICAL_OVERLAP_THRESHOLD` | 0.30 | Below this = potential contradiction |
| `SEMANTIC_SIMILARITY_THRESHOLD` | 0.45 | Below this = potential contradiction |
| `PIPELINE_TIMEOUT_SECONDS` | 120 | Max time per agent step |

## Database Schema

All data is stored in `data/runs.db` (SQLite):

- `runs` — Pipeline run metadata
- `agent_steps` — Individual agent prompts/responses
- `beliefs` — Extracted belief snapshots
- `contradictions` — Detected contradictions with scores
- `collection_progress` — Tracks completed combinations

## Task Domains

30 tasks across 3 domains:

| Domain | Tasks | Examples |
|--------|-------|----------|
| **Software Engineering** | se_001 – se_010 | Data pipeline, auth module, API service |
| **Research** | re_001 – re_010 | Literature review, methodology design |
| **Data Analysis** | da_001 – da_010 | Sales trends, customer segmentation |

## Agent Configurations

| Config | Agents | Pipeline |
|--------|--------|----------|
| **3-agent** | Planner → Implementer → Reviewer | Simple handoff |
| **5-agent** | Analyst → Architect → Implementer → Tester → Integrator | Standard team |
| **7-agent** | + Researcher, SecurityReviewer | Full team |

## Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests (coming soon)
5. Submit a pull request

## License

Apache License 2.0 — see [LICENSE](LICENSE) for details.

## Citation

If you use EpistemicGate in research, please cite:

```bibtex
@software{epistemicgate2024,
  author = {Malik, Rahul},
  title = {EpistemicGate: Detecting and Resolving Belief Contradictions in Multi-Agent LLM Pipelines},
  year = {2024},
  url = {https://github.com/rahul2006malik/EpistemicGate}
}
```

## Acknowledgments

Built with:
- [Ollama](https://ollama.com) — LLM inference
- [sentence-transformers](https://www.sbert.net/) — Semantic similarity
- [Pydantic](https://pydantic.dev/) — Data validation
- [SQLite](https://sqlite.org/) — Local persistence
