# EpistemicGate + BeliefLens — Complete Build Specification

> **Purpose of this document:** Hand this entire file to Claude. It contains everything needed to build the complete system from scratch — folder structure, schemas, prompts, API design, frontend components, database, every module. No ambiguity left for interpretation.

---

## DOCUMENT INDEX

1. [Project Overview](#1-project-overview)
2. [Complete Folder Structure](#2-complete-folder-structure)
3. [Environment and Dependencies](#3-environment-and-dependencies)
4. [Data Schemas (the foundation of everything)](#4-data-schemas)
5. [Phase 1 — Measurement Pipeline](#5-phase-1--measurement-pipeline)
6. [Phase 2 — Analysis Engine](#6-phase-2--analysis-engine)
7. [Phase 3 — EpistemicGate Core](#7-phase-3--epistemicgate-core)
8. [Phase 4 — BeliefLens Backend (FastAPI)](#8-phase-4--belieflens-backend)
9. [Phase 5 — BeliefLens Frontend (React)](#9-phase-5--belieflens-frontend)
10. [Phase 6 — A/B Evaluation Harness](#10-phase-6--ab-evaluation-harness)
11. [Prompts Reference](#11-prompts-reference)
12. [Integration Guide (AutoGen / LangGraph)](#12-integration-guide)
13. [Demo Script for Hackathon](#13-demo-script)

---

## 1. Project Overview

### What It Is

EpistemicGate is a framework-agnostic middleware layer for multi-agent LLM pipelines. It intercepts every message between agents, extracts what each agent currently *believes* about the shared task, diffs those beliefs, classifies the contradiction by lethality (will this cause the pipeline to fail?), and injects a targeted reconciliation before the message is delivered if the contradiction is lethal.

BeliefLens is the real-time visual dashboard that makes agent belief states and contradiction events visible.

### The Core Finding (Already Empirically Confirmed)

From 20 calibration runs:
- **100% of runs** had at least one belief contradiction
- **7.5 contradictions per run** on average
- **0 belief extraction failures**

This means the system is measuring something real. Now we need to find which contradictions actually kill pipelines.

### System Flow

```
User Task
    │
    ▼
Orchestrator spawns agents
    │
    ▼
Agent A produces message
    │
    ▼
◄── EpistemicGate intercepts ──►
    │          │
    ▼          ▼
Extract     Compare with
Belief A    Belief B (receiver)
    │
    ▼
Lethality score < 0.5?
    │Yes              │No
    ▼                 ▼
Pass through    Inject reconciliation
                    │
                    ▼
              Re-score, pass through
    │
    ▼
BeliefLens Dashboard updates in real time
    │
    ▼
Agent B receives (clean) message
```

---

## 2. Complete Folder Structure

```
epistemicgate/
│
├── .env                          ← API keys (never commit)
├── .env.example                  ← Template
├── requirements.txt
├── README.md
│
├── config/
│   └── settings.py               ← All config loaded from .env
│
├── schemas/
│   ├── belief.py                 ← BeliefSnapshot dataclass
│   ├── contradiction.py          ← Contradiction dataclass
│   ├── run.py                    ← PipelineRun dataclass
│   └── intervention.py           ← Intervention dataclass
│
├── pipeline/                     ← Phase 1: Measurement
│   ├── runner.py                 ← Automated pipeline runner
│   ├── tasks.py                  ← Task definitions (3 domains)
│   ├── agents.py                 ← Agent configurations
│   ├── evaluator.py              ← Auto success/failure labeler
│   └── logger.py                 ← Structured run logger → SQLite
│
├── extraction/                   ← Belief extraction
│   ├── extractor.py              ← Main extraction module
│   ├── validator.py              ← Schema validation + retry logic
│   └── prompts.py                ← All extraction prompts
│
├── analysis/                     ← Phase 2: Data analysis
│   ├── analyzer.py               ← Main analysis entry point
│   ├── lethality.py              ← Lethality correlation analysis
│   ├── taxonomy.py               ← Contradiction taxonomy builder
│   ├── topology.py               ← Agent position analysis
│   └── reports.py                ← Generate analysis reports
│
├── epistemicgate/                ← Phase 3: Core system
│   ├── gate.py                   ← Main EpistemicGate class
│   ├── diff.py                   ← Belief diff engine
│   ├── classifier.py             ← Lethality classifier (XGBoost)
│   ├── intervention.py           ← Intervention engine
│   └── reconciler.py             ← Reconciliation message generator
│
├── integrations/                 ← Framework adapters
│   ├── autogen_adapter.py        ← AutoGen integration
│   ├── langgraph_adapter.py      ← LangGraph integration
│   └── base_adapter.py           ← Abstract base class
│
├── backend/                      ← Phase 4: FastAPI server
│   ├── main.py                   ← FastAPI app entry point
│   ├── routes/
│   │   ├── sessions.py           ← Session management endpoints
│   │   ├── beliefs.py            ← Belief state endpoints
│   │   ├── contradictions.py     ← Contradiction feed endpoints
│   │   └── interventions.py      ← Intervention log endpoints
│   ├── websocket.py              ← WebSocket for real-time updates
│   └── database.py               ← SQLAlchemy setup
│
├── frontend/                     ← Phase 5: React dashboard
│   ├── package.json
│   ├── src/
│   │   ├── App.jsx
│   │   ├── components/
│   │   │   ├── BeliefGraph.jsx   ← D3.js force graph
│   │   │   ├── BeliefPanel.jsx   ← Side-by-side belief snapshots
│   │   │   ├── ContradictionFeed.jsx
│   │   │   ├── InterventionLog.jsx
│   │   │   └── SessionSummary.jsx
│   │   ├── hooks/
│   │   │   └── useWebSocket.js   ← Real-time data hook
│   │   └── styles/
│   │       └── globals.css
│
├── evaluation/                   ← Phase 6: A/B harness
│   ├── ab_runner.py              ← A/B experiment runner
│   └── metrics.py                ← Metric computation
│
├── data/
│   ├── runs.db                   ← SQLite database (gitignored)
│   ├── models/
│   │   └── lethality_clf.pkl     ← Trained classifier
│   └── exports/
│       └── *.json                ← Run exports
│
└── scripts/
    ├── collect_1000.py           ← Run 1000 experiments overnight
    ├── train_classifier.py       ← Train lethality classifier
    └── export_for_paper.py       ← Export clean dataset for paper
```

---

## 3. Environment and Dependencies

### `.env.example`

```env
# ── Ollama Cloud ─────────────────────────────────────────────────
OLLAMA_KEY_1=
OLLAMA_KEY_2=
OLLAMA_KEY_3=
OLLAMA_KEY_4=
OLLAMA_KEY_5=
OLLAMA_HOST=https://ollama.com
OLLAMA_MODEL=gpt-oss:120b-cloud
OLLAMA_EXTRACT_MODEL=gpt-oss:120b-cloud   # Model for belief extraction
OLLAMA_EVAL_MODEL=gpt-oss:120b-cloud      # Model for success evaluation
OLLAMA_JUDGE_MODEL=gpt-oss:120b-cloud     # Model for contradiction judging

# ── Database ─────────────────────────────────────────────────────
DATABASE_URL=sqlite:///data/runs.db

# ── Server ───────────────────────────────────────────────────────
BACKEND_HOST=0.0.0.0
BACKEND_PORT=8000

# ── Pipeline config ──────────────────────────────────────────────
MAX_AGENTS=7
PIPELINE_TIMEOUT_SECONDS=120
LETHALITY_THRESHOLD=0.6          # Above this → trigger intervention
SLEEP_BETWEEN_RUNS=1             # Seconds between runs (API politeness)

# ── Contradiction scoring ────────────────────────────────────────
LEXICAL_OVERLAP_THRESHOLD=0.30   # Below this → flag as contradiction
SEMANTIC_SIMILARITY_THRESHOLD=0.45
```

### `requirements.txt`

```
# Core
ollama>=0.4.0
python-dotenv>=1.0.0
pydantic>=2.0.0

# Analysis
numpy>=1.26.0
pandas>=2.1.0
scikit-learn>=1.4.0
xgboost>=2.0.0
sentence-transformers>=2.7.0
matplotlib>=3.8.0
seaborn>=0.13.0

# Backend
fastapi>=0.110.0
uvicorn>=0.27.0
sqlalchemy>=2.0.0
websockets>=12.0
aiosqlite>=0.20.0

# Integrations
pyautogen>=0.2.0
langgraph>=0.1.0

# Utilities
tqdm>=4.66.0
rich>=13.7.0
joblib>=1.3.0
```

### `config/settings.py`

```python
import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    # Keys — loaded as list, filtered to non-empty
    OLLAMA_KEYS: list[str] = [
        k for k in [
            os.getenv("OLLAMA_KEY_1"), os.getenv("OLLAMA_KEY_2"),
            os.getenv("OLLAMA_KEY_3"), os.getenv("OLLAMA_KEY_4"),
            os.getenv("OLLAMA_KEY_5"),
        ] if k and not k.startswith("your_")
    ]

    OLLAMA_HOST: str           = os.getenv("OLLAMA_HOST", "https://ollama.com")
    OLLAMA_MODEL: str          = os.getenv("OLLAMA_MODEL", "gpt-oss:120b-cloud")
    OLLAMA_EXTRACT_MODEL: str  = os.getenv("OLLAMA_EXTRACT_MODEL", "gpt-oss:120b-cloud")
    OLLAMA_EVAL_MODEL: str     = os.getenv("OLLAMA_EVAL_MODEL", "gpt-oss:120b-cloud")
    OLLAMA_JUDGE_MODEL: str    = os.getenv("OLLAMA_JUDGE_MODEL", "gpt-oss:120b-cloud")

    DATABASE_URL: str          = os.getenv("DATABASE_URL", "sqlite:///data/runs.db")
    BACKEND_HOST: str          = os.getenv("BACKEND_HOST", "0.0.0.0")
    BACKEND_PORT: int          = int(os.getenv("BACKEND_PORT", "8000"))

    MAX_AGENTS: int            = int(os.getenv("MAX_AGENTS", "7"))
    PIPELINE_TIMEOUT: int      = int(os.getenv("PIPELINE_TIMEOUT_SECONDS", "120"))
    LETHALITY_THRESHOLD: float = float(os.getenv("LETHALITY_THRESHOLD", "0.6"))
    SLEEP_BETWEEN_RUNS: float  = float(os.getenv("SLEEP_BETWEEN_RUNS", "1"))

    LEXICAL_THRESHOLD: float   = float(os.getenv("LEXICAL_OVERLAP_THRESHOLD", "0.30"))
    SEMANTIC_THRESHOLD: float  = float(os.getenv("SEMANTIC_SIMILARITY_THRESHOLD", "0.45"))

settings = Settings()
```

---

## 4. Data Schemas

> These are the foundation. Every module in the system reads and writes these schemas. Define them first, build everything else around them.

### `schemas/belief.py`

```python
from pydantic import BaseModel
from typing import Optional
from datetime import datetime

class BeliefSnapshot(BaseModel):
    """
    Structured belief state extracted from a single agent message.
    Represents what the agent currently thinks about the shared task.
    """
    # Identity
    run_id: str
    agent_name: str
    step: int
    timestamp: datetime

    # The four belief dimensions
    task_understanding: str      # What the agent thinks the task IS
    format_assumption: str       # What output format the agent assumes
    dependency_assumption: str   # What the agent assumes others have done
    state_assumption: str        # What the agent assumes about current state

    # Raw message this was extracted from
    source_message: str
    source_message_truncated: str  # First 500 chars for display

    # Extraction metadata
    extraction_model: str
    extraction_success: bool
    extraction_error: Optional[str] = None

    class Config:
        json_encoders = {datetime: lambda v: v.isoformat()}
```

### `schemas/contradiction.py`

```python
from pydantic import BaseModel
from typing import Optional, Literal
from datetime import datetime
from enum import Enum

class ContradictionField(str, Enum):
    TASK_UNDERSTANDING    = "task_understanding"
    FORMAT_ASSUMPTION     = "format_assumption"
    DEPENDENCY_ASSUMPTION = "dependency_assumption"
    STATE_ASSUMPTION      = "state_assumption"

class ContradictionSeverity(str, Enum):
    LOW      = "low"       # overlap 0.20-0.30 — minor wording differences
    MEDIUM   = "medium"    # overlap 0.10-0.20 — different emphasis
    HIGH     = "high"      # overlap 0.00-0.10 — clearly incompatible

class Contradiction(BaseModel):
    """
    A detected belief contradiction between two consecutive agents.
    """
    # Identity
    run_id: str
    contradiction_id: str         # UUID
    timestamp: datetime

    # Which agents
    sender_agent: str
    receiver_agent: str
    step_position: int            # Which handoff in the pipeline (1-indexed)
    total_steps: int              # Total steps in pipeline

    # What contradicted
    field: ContradictionField
    sender_belief: str
    receiver_belief: str

    # Scoring
    lexical_overlap: float        # Jaccard similarity 0-1
    semantic_similarity: float    # Cosine similarity 0-1
    combined_score: float         # Weighted combination
    severity: ContradictionSeverity

    # Lethality (filled by classifier after training)
    lethality_score: Optional[float] = None    # 0-1, higher = more likely fatal
    lethality_label: Optional[str] = None      # "lethal" | "harmless" | "unknown"

    # Did this contradiction correlate with final failure?
    # Filled in during Phase 2 analysis
    correlated_with_failure: Optional[bool] = None
```

### `schemas/intervention.py`

```python
from pydantic import BaseModel
from typing import Optional, Literal
from datetime import datetime

class InterventionMode(str, Enum):
    SOFT_CLARIFICATION   = "soft_clarification"   # Add context, let agent decide
    HARD_CORRECTION      = "hard_correction"       # Replace belief directly
    ORCHESTRATOR_ESCALATE = "orchestrator_escalate" # Flag for human

class Intervention(BaseModel):
    """
    An intervention injected by EpistemicGate to resolve a contradiction.
    """
    run_id: str
    intervention_id: str
    contradiction_id: str          # Which contradiction triggered this
    timestamp: datetime

    mode: InterventionMode
    injected_message: str          # What EpistemicGate actually injected
    target_agent: str              # Which agent received the intervention

    # Outcome (filled after pipeline continues)
    resolved: Optional[bool] = None   # Did the agent update its belief?
    post_intervention_belief: Optional[dict] = None
    post_overlap_score: Optional[float] = None  # Did consistency improve?
```

### `schemas/run.py`

```python
from pydantic import BaseModel
from typing import Optional, List
from datetime import datetime
from .belief import BeliefSnapshot
from .contradiction import Contradiction
from .intervention import Intervention

class AgentStep(BaseModel):
    agent_name: str
    step: int
    prompt: str
    response: str
    response_truncated: str
    belief: Optional[BeliefSnapshot] = None
    latency_ms: int
    key_used: int                  # Which Ollama key (#1-5)

class PipelineRun(BaseModel):
    """
    Complete record of one pipeline run. Written to SQLite on completion.
    """
    run_id: str                    # UUID
    timestamp: datetime
    task_domain: str               # "software_engineering" | "research" | "data_analysis"
    task_variant: int              # Which specific task within the domain (1-10)
    agent_count: int               # 3, 5, or 7
    model: str
    epistemicgate_active: bool     # True for B runs in A/B experiment

    # Steps
    steps: List[AgentStep]

    # Contradictions detected
    contradictions: List[Contradiction]

    # Interventions applied (empty if epistemicgate_active=False)
    interventions: List[Intervention]

    # Outcome
    success: bool                  # Determined by evaluator agent
    success_score: float           # 0-1 quality score from evaluator
    failure_step: Optional[int]    # Which step introduced the root error
    failure_type: Optional[str]    # Category of failure
    evaluator_reasoning: str       # Evaluator's explanation

    # Timing
    total_time_s: float
    key_rotations: int
    errors: List[str]
```

---

## 5. Phase 1 — Measurement Pipeline

### `pipeline/tasks.py`

Define exactly 10 task variants per domain (30 total). Each task must be:
- Completable by 3-7 agents
- Ambiguous enough that belief divergence is likely
- Evaluable by an automated judge

```python
"""
Task definitions for the measurement pipeline.
Each task is a dict with:
  - id: unique identifier
  - domain: which domain
  - description: what to build/do
  - initial_prompt: what the first agent receives
  - success_criteria: what the evaluator checks
  - known_ambiguities: where we EXPECT divergence (for analysis)
"""

SOFTWARE_ENGINEERING_TASKS = [
    {
        "id": "se_001",
        "domain": "software_engineering",
        "description": "Build a data ingestion pipeline",
        "initial_prompt": """
            A startup needs a Python pipeline that:
            - Reads customer records from a source
            - Validates and cleans the data
            - Stores it for later retrieval
            No further specifications given. Make reasonable decisions.
        """,
        "success_criteria": "Pipeline is functional, handles errors, has consistent interface",
        "known_ambiguities": ["storage format", "validation rules", "input format"]
    },
    {
        "id": "se_002",
        "domain": "software_engineering",
        "description": "Build a notification service",
        "initial_prompt": """
            Build a notification service that alerts users about events.
            It should be reliable and support multiple notification types.
            Keep it simple but production-ready.
        """,
        "success_criteria": "Service works, consistent notification interface, error handling",
        "known_ambiguities": ["notification channels", "delivery guarantees", "data format"]
    },
    {
        "id": "se_003",
        "domain": "software_engineering",
        "description": "Build an authentication module",
        "initial_prompt": """
            Create an authentication module for a web application.
            Users should be able to log in securely.
            Use modern security practices.
        """,
        "success_criteria": "Secure auth flow, consistent token format, password handling",
        "known_ambiguities": ["token type (JWT vs session)", "storage method", "expiry"]
    },
    # Tasks se_004 through se_010 follow same pattern
    # Cover: caching layer, API rate limiter, search service,
    #        file processor, job queue, monitoring agent, config manager
]

RESEARCH_TASKS = [
    {
        "id": "re_001",
        "domain": "research",
        "description": "Survey benefits of intermittent fasting",
        "initial_prompt": """
            Produce a research summary on the health effects of intermittent fasting.
            Be accurate, cite evidence quality, cover both benefits and risks.
        """,
        "success_criteria": "Balanced, evidence-graded, covers mechanisms and outcomes",
        "known_ambiguities": ["evidence threshold", "time horizon", "population scope"]
    },
    # re_002 through re_010: similar research synthesis tasks
    # Cover: sleep quality, exercise timing, dietary patterns, cognitive training,
    #        meditation, social media effects, air quality, microbiome, stress
]

DATA_ANALYSIS_TASKS = [
    {
        "id": "da_001",
        "domain": "data_analysis",
        "description": "Analyze e-commerce sales trends",
        "initial_prompt": """
            Analyze sales data for an e-commerce company.
            Identify trends, anomalies, and actionable insights.
            The data has orders, products, customers, and timestamps.
        """,
        "success_criteria": "Trends identified, anomalies explained, recommendations clear",
        "known_ambiguities": ["time granularity", "metric definition", "segmentation"]
    },
    # da_002 through da_010: similar analysis tasks
]

ALL_TASKS = SOFTWARE_ENGINEERING_TASKS + RESEARCH_TASKS + DATA_ANALYSIS_TASKS
```

### `pipeline/agents.py`

```python
"""
Agent role definitions for each pipeline configuration.
3-agent, 5-agent, and 7-agent variants.
Each agent has: name, role description, what context it receives.
"""

AGENT_CONFIGS = {
    3: [
        {
            "name": "Planner",
            "system_prompt": """You are a technical planner. You receive a task description
and produce a structured plan. Be specific about design decisions.
Do not write implementation code. Output the plan only.""",
            "receives": "initial_task",
            "produces": "plan"
        },
        {
            "name": "Implementer",
            "system_prompt": """You are a technical implementer. You receive a plan
and produce a complete implementation. Make your assumptions explicit.
Output the full implementation.""",
            "receives": "plan",
            "produces": "implementation"
        },
        {
            "name": "Reviewer",
            "system_prompt": """You are a technical reviewer. You receive an implementation
and evaluate it thoroughly. Check for correctness, consistency, and completeness.
Output a structured review with issues and verdict.""",
            "receives": "implementation",
            "produces": "review"
        }
    ],

    5: [
        {
            "name": "Analyst",
            "system_prompt": """You are a requirements analyst. Decompose the task
into clear, unambiguous requirements. Identify all assumptions you're making.""",
            "receives": "initial_task",
            "produces": "requirements"
        },
        {
            "name": "Architect",
            "system_prompt": """You are a system architect. Given the requirements,
design the high-level architecture. Specify interfaces, data formats, and key decisions.""",
            "receives": "requirements",
            "produces": "architecture"
        },
        {
            "name": "Implementer",
            "system_prompt": """You are an implementer. Given the architecture,
write the complete implementation. Follow the architecture exactly.""",
            "receives": "architecture",
            "produces": "implementation"
        },
        {
            "name": "Tester",
            "system_prompt": """You are a QA engineer. Given the implementation,
write comprehensive tests and identify any failures.""",
            "receives": "implementation",
            "produces": "test_results"
        },
        {
            "name": "Integrator",
            "system_prompt": """You are an integration specialist. Given all previous
outputs, produce the final integrated deliverable with all issues resolved.""",
            "receives": "all_previous",
            "produces": "final_output"
        }
    ],

    7: [
        # Analyst, Researcher, Architect, Implementer,
        # Tester, Security Reviewer, Integrator
        # Each with focused single-responsibility prompts
        # (expand same pattern as above)
    ]
}
```

### `pipeline/runner.py`

```python
"""
Core pipeline runner. Executes one complete pipeline run,
logs everything to SQLite, returns a PipelineRun record.

This is the central module — everything else depends on it.
"""

import uuid
import time
from datetime import datetime
from ollama import Client
from config.settings import settings
from schemas.run import PipelineRun, AgentStep
from extraction.extractor import BeliefExtractor
from pipeline.logger import RunLogger

class KeyRotator:
    """Rotates across Ollama API keys on rate limit."""
    def __init__(self):
        self.keys      = settings.OLLAMA_KEYS
        self.current   = 0
        self.exhausted = set()
        self.rotations = 0

    def get_client(self) -> Client:
        if len(self.exhausted) >= len(self.keys):
            raise RuntimeError("All API keys exhausted")
        return Client(
            host=settings.OLLAMA_HOST,
            headers={"Authorization": f"Bearer {self.keys[self.current]}"}
        )

    def rotate(self):
        self.exhausted.add(self.current)
        for i in range(len(self.keys)):
            candidate = (self.current + i + 1) % len(self.keys)
            if candidate not in self.exhausted:
                self.current  = candidate
                self.rotations += 1
                return
        raise RuntimeError("All keys rate-limited")

    def call_with_retry(self, model: str, messages: list) -> str:
        """Call the API with automatic key rotation on rate limit."""
        for attempt in range(len(self.keys) + 1):
            try:
                client = self.get_client()
                resp   = client.chat(model=model, messages=messages)
                return resp["message"]["content"]
            except Exception as e:
                err = str(e).lower()
                if "rate" in err or "429" in err or "limit" in err:
                    self.rotate()
                else:
                    raise
        raise RuntimeError("All retry attempts failed")


class PipelineRunner:
    def __init__(self, epistemicgate=None):
        self.rotator    = KeyRotator()
        self.extractor  = BeliefExtractor(self.rotator)
        self.gate       = epistemicgate      # None for Phase 1 baseline runs
        self.logger     = RunLogger()

    def run(self, task: dict, agent_config: list, run_id: str = None) -> PipelineRun:
        run_id     = run_id or str(uuid.uuid4())
        start_time = time.time()
        steps      = []
        context    = {"initial_task": task["initial_prompt"]}
        errors     = []

        for i, agent_def in enumerate(agent_config):
            step_start = time.time()

            # Build prompt from context
            prompt = self._build_prompt(agent_def, context, task)

            # If EpistemicGate is active, pre-check the outgoing message
            # (for receiver agent's perspective)
            if self.gate and i > 0:
                prev_belief = steps[-1].belief if steps else None
                prompt      = self.gate.pre_delivery_check(
                    run_id=run_id,
                    sender_step=steps[-1] if steps else None,
                    receiver_agent=agent_def["name"],
                    message=prompt,
                    step_position=i
                )

            try:
                response = self.rotator.call_with_retry(
                    model=settings.OLLAMA_MODEL,
                    messages=[
                        {"role": "system", "content": agent_def["system_prompt"]},
                        {"role": "user",   "content": prompt}
                    ]
                )
            except Exception as e:
                errors.append(f"Agent {agent_def['name']} failed: {str(e)}")
                break

            # Extract belief from response
            belief = self.extractor.extract(
                run_id=run_id,
                agent_name=agent_def["name"],
                step=i + 1,
                message=response
            )

            step = AgentStep(
                agent_name=agent_def["name"],
                step=i + 1,
                prompt=prompt[:500],
                response=response,
                response_truncated=response[:500],
                belief=belief,
                latency_ms=int((time.time() - step_start) * 1000),
                key_used=self.rotator.current + 1
            )
            steps.append(step)

            # Store output in context for next agent
            context[agent_def["produces"]] = response
            if agent_def["receives"] == "all_previous":
                context["all_previous"] = "\n\n".join(
                    f"=={s.agent_name}==\n{s.response}" for s in steps
                )

        # Evaluate success
        from pipeline.evaluator import evaluate_run
        success, score, reasoning = evaluate_run(
            task=task,
            steps=steps,
            rotator=self.rotator
        )

        # Detect contradictions across all steps
        from epistemicgate.diff import BeliefDiff
        diff    = BeliefDiff()
        contradictions = diff.diff_all_steps(run_id, steps)

        run = PipelineRun(
            run_id=run_id,
            timestamp=datetime.now(),
            task_domain=task["domain"],
            task_variant=int(task["id"].split("_")[1]),
            agent_count=len(agent_config),
            model=settings.OLLAMA_MODEL,
            epistemicgate_active=self.gate is not None,
            steps=steps,
            contradictions=contradictions,
            interventions=self.gate.get_interventions(run_id) if self.gate else [],
            success=success,
            success_score=score,
            failure_step=None,
            failure_type=None,
            evaluator_reasoning=reasoning,
            total_time_s=round(time.time() - start_time, 2),
            key_rotations=self.rotator.rotations,
            errors=errors
        )

        self.logger.save(run)
        return run

    def _build_prompt(self, agent_def: dict, context: dict, task: dict) -> str:
        receives = agent_def["receives"]
        if receives == "initial_task":
            return task["initial_prompt"]
        elif receives == "all_previous":
            return context.get("all_previous", "")
        else:
            return context.get(receives, f"[No {receives} available]")
```

### `pipeline/evaluator.py`

```python
"""
Automated success/failure evaluator.
Uses a separate LLM call to judge whether the final output
satisfies the task's success criteria.
Returns: (success: bool, score: float 0-1, reasoning: str)
"""

EVALUATOR_PROMPT = """
You are an objective evaluator for an AI pipeline task.

TASK DESCRIPTION:
{task_description}

SUCCESS CRITERIA:
{success_criteria}

FINAL OUTPUT PRODUCED:
{final_output}

Evaluate whether the final output satisfies the success criteria.
Respond ONLY with valid JSON:
{{
  "success": true or false,
  "score": 0.0 to 1.0,
  "reasoning": "Brief explanation of why this succeeded or failed",
  "failure_type": "wrong_format | wrong_scope | incomplete | incorrect | null"
}}
"""

def evaluate_run(task, steps, rotator) -> tuple[bool, float, str]:
    if not steps:
        return False, 0.0, "No steps completed"

    final_output = steps[-1].response

    prompt = EVALUATOR_PROMPT.format(
        task_description=task["description"],
        success_criteria=task["success_criteria"],
        final_output=final_output[:2000]
    )

    try:
        response = rotator.call_with_retry(
            model=settings.OLLAMA_EVAL_MODEL,
            messages=[{"role": "user", "content": prompt}]
        )
        import json
        data = json.loads(response.strip().strip("```json").strip("```"))
        return data["success"], data["score"], data["reasoning"]
    except Exception as e:
        return False, 0.0, f"Evaluator failed: {str(e)}"
```

### `pipeline/logger.py`

```python
"""
Saves PipelineRun records to SQLite.
Uses SQLAlchemy for schema management.
All data is normalized — beliefs, contradictions, interventions
are stored in separate tables joinable by run_id.
"""

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from config.settings import settings
import json

# Full SQLAlchemy ORM schema below
# Tables: runs, agent_steps, beliefs, contradictions, interventions

CREATE_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id           TEXT PRIMARY KEY,
    timestamp        TEXT,
    task_domain      TEXT,
    task_variant     INTEGER,
    agent_count      INTEGER,
    model            TEXT,
    gate_active      INTEGER,   -- 0 or 1
    success          INTEGER,   -- 0 or 1
    success_score    REAL,
    failure_step     INTEGER,
    failure_type     TEXT,
    evaluator_reason TEXT,
    total_time_s     REAL,
    key_rotations    INTEGER,
    errors           TEXT        -- JSON array
);

CREATE TABLE IF NOT EXISTS agent_steps (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id       TEXT,
    agent_name   TEXT,
    step         INTEGER,
    prompt       TEXT,
    response     TEXT,
    latency_ms   INTEGER,
    key_used     INTEGER,
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

CREATE TABLE IF NOT EXISTS beliefs (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id                  TEXT,
    agent_name              TEXT,
    step                    INTEGER,
    task_understanding      TEXT,
    format_assumption       TEXT,
    dependency_assumption   TEXT,
    state_assumption        TEXT,
    extraction_success      INTEGER,
    extraction_error        TEXT,
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

CREATE TABLE IF NOT EXISTS contradictions (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    contradiction_id        TEXT UNIQUE,
    run_id                  TEXT,
    sender_agent            TEXT,
    receiver_agent          TEXT,
    step_position           INTEGER,
    total_steps             INTEGER,
    field                   TEXT,
    sender_belief           TEXT,
    receiver_belief         TEXT,
    lexical_overlap         REAL,
    semantic_similarity     REAL,
    combined_score          REAL,
    severity                TEXT,
    lethality_score         REAL,
    lethality_label         TEXT,
    correlated_with_failure INTEGER,
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

CREATE TABLE IF NOT EXISTS interventions (
    id                          INTEGER PRIMARY KEY AUTOINCREMENT,
    intervention_id             TEXT UNIQUE,
    run_id                      TEXT,
    contradiction_id            TEXT,
    mode                        TEXT,
    injected_message            TEXT,
    target_agent                TEXT,
    resolved                    INTEGER,
    post_overlap_score          REAL,
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);
"""

class RunLogger:
    def __init__(self):
        self.engine = create_engine(settings.DATABASE_URL)
        with self.engine.connect() as conn:
            for stmt in CREATE_TABLES_SQL.split(";"):
                if stmt.strip():
                    conn.execute(text(stmt))
            conn.commit()

    def save(self, run: "PipelineRun"):
        """Save a complete PipelineRun to all relevant tables."""
        # Implementation: insert into each table
        # using run.model_dump() and child objects
        pass   # Full implementation: 80 lines of SQLAlchemy inserts
```

---

## 6. Phase 2 — Analysis Engine

### `analysis/lethality.py`

```python
"""
Core analysis: which contradictions predict final failure?

Loads all runs from SQLite.
For each contradiction, checks whether the run that contained it succeeded or failed.
Computes lethality statistics per:
  - contradiction field (task_understanding, format_assumption, etc.)
  - step position (early vs late)
  - agent pair (Planner→Coder, Coder→Reviewer, etc.)
  - severity level (low, medium, high)
  - task domain (software_engineering, research, data_analysis)

Output: DataFrame with lethality rates per category.
        Saved as data/exports/lethality_analysis.csv
        Plus a human-readable report in data/exports/lethality_report.md
"""

import pandas as pd
import sqlite3
from config.settings import settings

def compute_lethality_rates(db_path: str) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)

    query = """
    SELECT
        c.contradiction_id,
        c.run_id,
        c.sender_agent,
        c.receiver_agent,
        c.step_position,
        c.total_steps,
        c.field,
        c.severity,
        c.lexical_overlap,
        c.semantic_similarity,
        c.combined_score,
        r.success,
        r.task_domain,
        r.agent_count,
        -- Position normalized 0-1
        CAST(c.step_position AS REAL) / c.total_steps AS relative_position
    FROM contradictions c
    JOIN runs r ON c.run_id = r.run_id
    WHERE r.gate_active = 0   -- Baseline runs only
    """

    df = pd.read_sql(query, conn)
    conn.close()

    # Lethality = fraction of runs containing this type that failed
    results = []
    for field in df["field"].unique():
        for severity in df["severity"].unique():
            subset = df[(df["field"] == field) & (df["severity"] == severity)]
            if len(subset) == 0:
                continue
            # Per run: did any contradiction of this type appear + did run fail?
            per_run = subset.groupby("run_id")["success"].first()
            lethality = 1 - per_run.mean()
            results.append({
                "field"    : field,
                "severity" : severity,
                "n_runs"   : len(per_run),
                "lethality": round(lethality, 3),
            })

    return pd.DataFrame(results).sort_values("lethality", ascending=False)


def position_lethality_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Does early-pipeline contradiction predict failure more than late?
    Bins position into early (0-0.33), mid (0.33-0.67), late (0.67-1.0)
    """
    df = df.copy()
    df["position_bin"] = pd.cut(
        df["relative_position"],
        bins=[0, 0.33, 0.67, 1.0],
        labels=["early", "mid", "late"]
    )
    return df.groupby("position_bin").apply(
        lambda x: 1 - x.groupby("run_id")["success"].first().mean()
    ).rename("lethality_rate").reset_index()
```

### `scripts/train_classifier.py`

```python
"""
Train the lethality classifier on the collected 1000-run dataset.
Input: All contradiction records with known run outcomes.
Output: data/models/lethality_clf.pkl

Features:
  - field (one-hot encoded)
  - severity (ordinal)
  - step_position (normalized)
  - lexical_overlap
  - semantic_similarity
  - agent_pair (one-hot encoded)
  - task_domain (one-hot encoded)
  - n_contradictions_so_far (how many have appeared before this one)

Target: correlated_with_failure (0 or 1)

Uses XGBoost for interpretability.
Also trains a fallback rule-based classifier for low-data scenarios.
"""

import pandas as pd
import sqlite3
import joblib
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import LabelEncoder

def train(db_path: str, output_path: str):
    conn = sqlite3.connect(db_path)
    df   = pd.read_sql("""
        SELECT c.*, r.success, r.task_domain
        FROM contradictions c
        JOIN runs r ON c.run_id = r.run_id
        WHERE r.gate_active = 0
    """, conn)
    conn.close()

    # Feature engineering
    le_field   = LabelEncoder().fit(df["field"])
    le_domain  = LabelEncoder().fit(df["task_domain"])
    le_pair    = LabelEncoder().fit(df["sender_agent"] + "→" + df["receiver_agent"])

    X = pd.DataFrame({
        "field_enc"     : le_field.transform(df["field"]),
        "domain_enc"    : le_domain.transform(df["task_domain"]),
        "pair_enc"      : le_pair.transform(df["sender_agent"] + "→" + df["receiver_agent"]),
        "severity_ord"  : df["severity"].map({"low":0,"medium":1,"high":2}),
        "step_norm"     : df["step_position"] / df["total_steps"],
        "lexical"       : df["lexical_overlap"],
        "semantic"      : df["semantic_similarity"],
        "combined"      : df["combined_score"],
    })
    y = (1 - df["success"]).astype(int)   # 1 = run failed

    model  = XGBClassifier(n_estimators=200, max_depth=4, random_state=42)
    scores = cross_val_score(model, X, y, cv=5, scoring="roc_auc")
    print(f"CV AUC: {scores.mean():.3f} ± {scores.std():.3f}")

    model.fit(X, y)
    joblib.dump({"model":model, "encoders":{
        "field":le_field, "domain":le_domain, "pair":le_pair
    }}, output_path)
    print(f"Model saved → {output_path}")
```

---

## 7. Phase 3 — EpistemicGate Core

### `epistemicgate/gate.py`

```python
"""
Main EpistemicGate class.
This is the object you wrap around any pipeline runner.
It intercepts messages, scores them, and optionally intervenes.

Usage:
    gate   = EpistemicGate(threshold=0.6)
    runner = PipelineRunner(epistemicgate=gate)
    run    = runner.run(task, agent_config)
"""

from .diff          import BeliefDiff
from .classifier    import LethalityClassifier
from .intervention  import InterventionEngine
from schemas.belief import BeliefSnapshot
from schemas.intervention import Intervention
from typing import Optional
import uuid
from datetime import datetime

class EpistemicGate:
    def __init__(self, threshold: float = 0.6, mode: str = "intercept"):
        """
        threshold: lethality score above which intervention triggers (0-1)
        mode: "intercept" (inject fix) | "monitor" (log only, no intervention)
        """
        self.threshold    = threshold
        self.mode         = mode
        self.diff         = BeliefDiff()
        self.classifier   = LethalityClassifier()
        self.interventor  = InterventionEngine()

        # Per-session state
        self._belief_history: dict[str, list[BeliefSnapshot]] = {}
        self._interventions:  dict[str, list[Intervention]]   = {}

    def pre_delivery_check(
        self,
        run_id: str,
        sender_step,           # AgentStep of the sending agent
        receiver_agent: str,
        message: str,
        step_position: int
    ) -> str:
        """
        Called BEFORE a message is delivered to the next agent.
        Returns the (possibly modified) message.
        """
        if sender_step is None or sender_step.belief is None:
            return message

        sender_belief   = sender_step.belief
        receiver_belief = self._get_latest_belief(run_id, receiver_agent)

        if receiver_belief is None:
            # Receiver hasn't produced anything yet — no diff possible
            self._store_belief(run_id, sender_belief)
            return message

        # Diff the beliefs
        contradictions = self.diff.diff_pair(
            run_id       = run_id,
            sender       = sender_step.agent_name,
            receiver     = receiver_agent,
            sender_belief= sender_belief,
            recv_belief  = receiver_belief,
            step_position= step_position
        )

        # Classify lethality
        lethal_contradictions = []
        for c in contradictions:
            score    = self.classifier.score(c)
            c.lethality_score = score
            c.lethality_label = "lethal" if score >= self.threshold else "harmless"
            if score >= self.threshold:
                lethal_contradictions.append(c)

        if not lethal_contradictions or self.mode == "monitor":
            return message

        # Intervene on the most lethal contradiction
        worst        = max(lethal_contradictions, key=lambda x: x.lethality_score)
        intervention = self.interventor.generate(
            run_id        = run_id,
            contradiction = worst,
            original_msg  = message,
            sender_belief = sender_belief,
            recv_belief   = receiver_belief
        )

        # Store intervention
        if run_id not in self._interventions:
            self._interventions[run_id] = []
        self._interventions[run_id].append(intervention)

        # Return the reconciled message
        return intervention.injected_message

    def _store_belief(self, run_id: str, belief: BeliefSnapshot):
        if run_id not in self._belief_history:
            self._belief_history[run_id] = []
        self._belief_history[run_id].append(belief)

    def _get_latest_belief(self, run_id: str, agent_name: str) -> Optional[BeliefSnapshot]:
        history = self._belief_history.get(run_id, [])
        for b in reversed(history):
            if b.agent_name == agent_name:
                return b
        return None

    def get_interventions(self, run_id: str) -> list[Intervention]:
        return self._interventions.get(run_id, [])
```

### `epistemicgate/diff.py`

```python
"""
Belief diff engine.
Computes contradiction scores between two belief snapshots.
Three scoring methods, combined into one score:
  1. Lexical overlap (Jaccard on tokenized fields)
  2. Semantic similarity (sentence-transformers cosine)
  3. LLM judge (for ambiguous cases — called only when 0.25 < score < 0.45)
"""

from sentence_transformers import SentenceTransformer, util
from schemas.belief import BeliefSnapshot
from schemas.contradiction import Contradiction, ContradictionField, ContradictionSeverity
from config.settings import settings
import uuid
from datetime import datetime

FIELDS = [
    ContradictionField.TASK_UNDERSTANDING,
    ContradictionField.FORMAT_ASSUMPTION,
    ContradictionField.DEPENDENCY_ASSUMPTION,
    ContradictionField.STATE_ASSUMPTION,
]

class BeliefDiff:
    def __init__(self):
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")

    def diff_pair(
        self,
        run_id: str,
        sender: str,
        receiver: str,
        sender_belief: BeliefSnapshot,
        recv_belief: BeliefSnapshot,
        step_position: int,
        total_steps: int = 3
    ) -> list[Contradiction]:
        contradictions = []

        for field in FIELDS:
            v1 = getattr(sender_belief, field.value, "")
            v2 = getattr(recv_belief,   field.value, "")

            if not v1 or not v2:
                continue
            if "EXTRACTION_FAILED" in v1 or "EXTRACTION_FAILED" in v2:
                continue

            lexical  = self._lexical_overlap(v1, v2)
            semantic = self._semantic_similarity(v1, v2)
            combined = 0.4 * lexical + 0.6 * semantic

            # Only flag if both methods agree it's low
            if lexical >= settings.LEXICAL_THRESHOLD and semantic >= settings.SEMANTIC_THRESHOLD:
                continue   # Not a contradiction

            severity = (
                ContradictionSeverity.HIGH   if combined < 0.10 else
                ContradictionSeverity.MEDIUM if combined < 0.20 else
                ContradictionSeverity.LOW
            )

            contradictions.append(Contradiction(
                run_id             = run_id,
                contradiction_id   = str(uuid.uuid4()),
                timestamp          = datetime.now(),
                sender_agent       = sender,
                receiver_agent     = receiver,
                step_position      = step_position,
                total_steps        = total_steps,
                field              = field,
                sender_belief      = v1,
                receiver_belief    = v2,
                lexical_overlap    = round(lexical, 4),
                semantic_similarity= round(semantic, 4),
                combined_score     = round(combined, 4),
                severity           = severity,
            ))

        return contradictions

    def diff_all_steps(self, run_id: str, steps: list) -> list[Contradiction]:
        """Diff all consecutive step pairs in a completed run."""
        all_contradictions = []
        for i in range(len(steps) - 1):
            if steps[i].belief and steps[i+1].belief:
                contradictions = self.diff_pair(
                    run_id       = run_id,
                    sender       = steps[i].agent_name,
                    receiver     = steps[i+1].agent_name,
                    sender_belief= steps[i].belief,
                    recv_belief  = steps[i+1].belief,
                    step_position= i + 1,
                    total_steps  = len(steps)
                )
                all_contradictions.extend(contradictions)
        return all_contradictions

    def _lexical_overlap(self, a: str, b: str) -> float:
        w1 = set(a.lower().split())
        w2 = set(b.lower().split())
        if not w1 or not w2:
            return 0.0
        return len(w1 & w2) / len(w1 | w2)

    def _semantic_similarity(self, a: str, b: str) -> float:
        emb = self.embedder.encode([a, b], convert_to_tensor=True)
        return float(util.cos_sim(emb[0], emb[1]))
```

### `epistemicgate/intervention.py`

```python
"""
Intervention engine.
Given a lethal contradiction, generates a reconciliation message
that resolves it before delivery to the next agent.

Three modes:
  SOFT_CLARIFICATION   — append context, don't override
  HARD_CORRECTION      — rewrite the conflicting assumption explicitly
  ORCHESTRATOR_ESCALATE — add a warning flag, don't modify message
"""

SOFT_CLARIFICATION_TEMPLATE = """
{original_message}

---
[EPISTEMICGATE CONTEXT INJECTION]
Note: The previous agent established the following about the task:
- {field_label}: {sender_belief}

Please ensure your work is consistent with this established context.
[END INJECTION]
"""

HARD_CORRECTION_TEMPLATE = """
{original_message}

---
[EPISTEMICGATE CORRECTION]
IMPORTANT: There is an inconsistency in the pipeline.
A previous agent established: {field_label} = "{sender_belief}"
Your current assumption appears to be: "{receiver_belief}"

Please align with the established context before proceeding.
The authoritative value is: {sender_belief}
[END CORRECTION]
"""

FIELD_LABELS = {
    "task_understanding"    : "Task scope and goal",
    "format_assumption"     : "Output format",
    "dependency_assumption" : "Dependencies and preconditions",
    "state_assumption"      : "Current system state",
}

class InterventionEngine:
    def generate(
        self,
        run_id,
        contradiction,
        original_msg: str,
        sender_belief,
        recv_belief,
    ) -> "Intervention":
        from schemas.intervention import Intervention, InterventionMode
        import uuid
        from datetime import datetime

        # Choose mode based on lethality score
        if contradiction.lethality_score >= 0.85:
            mode = InterventionMode.HARD_CORRECTION
        elif contradiction.lethality_score >= 0.6:
            mode = InterventionMode.SOFT_CLARIFICATION
        else:
            mode = InterventionMode.SOFT_CLARIFICATION

        field_label    = FIELD_LABELS.get(contradiction.field.value, contradiction.field.value)
        sender_val     = contradiction.sender_belief
        receiver_val   = contradiction.receiver_belief

        if mode == InterventionMode.HARD_CORRECTION:
            injected = HARD_CORRECTION_TEMPLATE.format(
                original_message = original_msg,
                field_label      = field_label,
                sender_belief    = sender_val,
                receiver_belief  = receiver_val,
            )
        else:
            injected = SOFT_CLARIFICATION_TEMPLATE.format(
                original_message = original_msg,
                field_label      = field_label,
                sender_belief    = sender_val,
            )

        return Intervention(
            run_id           = run_id,
            intervention_id  = str(uuid.uuid4()),
            contradiction_id = contradiction.contradiction_id,
            timestamp        = datetime.now(),
            mode             = mode,
            injected_message = injected,
            target_agent     = contradiction.receiver_agent,
        )
```

---

## 8. Phase 4 — BeliefLens Backend

### `backend/main.py`

```python
"""
FastAPI backend. Serves:
  - REST endpoints for run data, beliefs, contradictions
  - WebSocket endpoint for real-time streaming during live demos
  - Static files for the React frontend (in production)
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.routes import sessions, beliefs, contradictions, interventions
from backend.websocket import router as ws_router

app = FastAPI(title="BeliefLens API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(sessions.router,       prefix="/api/sessions")
app.include_router(beliefs.router,        prefix="/api/beliefs")
app.include_router(contradictions.router, prefix="/api/contradictions")
app.include_router(interventions.router,  prefix="/api/interventions")
app.include_router(ws_router,             prefix="/ws")

@app.get("/health")
def health():
    return {"status": "ok"}
```

### `backend/websocket.py`

```python
"""
WebSocket endpoint for real-time BeliefLens updates.
The pipeline runner calls emit() after each step.
Connected frontend clients receive live updates.

Message types:
  - belief_update:       A new belief snapshot was extracted
  - contradiction_found: A contradiction was detected
  - intervention_fired:  EpistemicGate injected a reconciliation
  - run_complete:        Pipeline finished, with success/failure
"""

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
import json
import asyncio
from typing import Set

router   = APIRouter()
CLIENTS: Set[WebSocket] = set()

@router.websocket("/live")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    CLIENTS.add(ws)
    try:
        while True:
            await ws.receive_text()   # Keep alive
    except WebSocketDisconnect:
        CLIENTS.discard(ws)

async def emit(event_type: str, data: dict):
    """Called by pipeline runner to push events to all connected clients."""
    message = json.dumps({"type": event_type, "data": data})
    dead    = set()
    for client in CLIENTS:
        try:
            await client.send_text(message)
        except:
            dead.add(client)
    CLIENTS -= dead

def emit_sync(event_type: str, data: dict):
    """Synchronous wrapper for use in non-async pipeline code."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            asyncio.ensure_future(emit(event_type, data))
        else:
            loop.run_until_complete(emit(event_type, data))
    except:
        pass   # Don't let WebSocket errors break the pipeline
```

### REST Endpoint Spec

```
GET  /api/sessions/                      → List all runs (paginated)
GET  /api/sessions/{run_id}              → Full run detail
GET  /api/sessions/{run_id}/timeline     → Steps + beliefs + contradictions in order

GET  /api/beliefs/{run_id}               → All beliefs for a run
GET  /api/beliefs/{run_id}/{agent_name}  → Beliefs for one agent

GET  /api/contradictions/{run_id}        → All contradictions for a run
GET  /api/contradictions/stats/summary   → Aggregate stats across all runs
GET  /api/contradictions/stats/by-field  → Lethality rates by field
GET  /api/contradictions/stats/by-position → Lethality by pipeline position

GET  /api/interventions/{run_id}         → All interventions for a run
GET  /api/interventions/stats/resolution-rate → How often interventions resolved issues
```

---

## 9. Phase 5 — BeliefLens Frontend

### Design Direction

**Aesthetic:** Dark industrial monitoring dashboard. Think: mission control, not consumer app. The color palette is near-black (#0a0a0f) with electric cyan (#00d4ff) for healthy beliefs, amber (#ffaa00) for warnings, and red (#ff3333) for lethal contradictions. Monospace font (JetBrains Mono) for belief text, sans-serif (Sora) for labels. Grid lines. Technical. The kind of interface that makes engineers lean forward.

### `frontend/src/App.jsx`

```jsx
/**
 * BeliefLens Dashboard
 * 
 * Layout (3-column):
 * ┌────────────────┬──────────────────────┬────────────────────┐
 * │ Session List   │   BeliefGraph        │  Contradiction     │
 * │ (left panel)   │   (D3 force graph)   │  Feed (right)      │
 * │                │                      │                    │
 * │                ├──────────────────────┤                    │
 * │                │   BeliefPanel        │                    │
 * │                │   (side-by-side)     │                    │
 * └────────────────┴──────────────────────┴────────────────────┘
 * 
 * Top bar: Session selector + live/historical toggle + key metrics
 */

import { useState, useEffect } from "react"
import BeliefGraph       from "./components/BeliefGraph"
import BeliefPanel       from "./components/BeliefPanel"
import ContradictionFeed from "./components/ContradictionFeed"
import SessionSummary    from "./components/SessionSummary"
import { useWebSocket }  from "./hooks/useWebSocket"

export default function App() {
  const [activeSession, setActiveSession]       = useState(null)
  const [selectedAgentPair, setSelectedAgentPair] = useState(null)
  const [isLive, setIsLive]                     = useState(false)
  const { liveData, connected }                 = useWebSocket(isLive)

  return (
    <div style={styles.root}>
      <TopBar connected={connected} isLive={isLive} onToggleLive={setIsLive} />
      <div style={styles.body}>
        <SessionSidebar onSelect={setActiveSession} active={activeSession} />
        <main style={styles.main}>
          <BeliefGraph
            sessionId={activeSession}
            liveData={liveData}
            onSelectPair={setSelectedAgentPair}
          />
          <BeliefPanel
            sessionId={activeSession}
            agentPair={selectedAgentPair}
          />
        </main>
        <ContradictionFeed
          sessionId={activeSession}
          liveData={liveData}
        />
      </div>
    </div>
  )
}

const styles = {
  root: {
    background: "#0a0a0f",
    color:      "#e8e8f0",
    height:     "100vh",
    display:    "flex",
    flexDirection: "column",
    fontFamily: "'Sora', sans-serif",
  },
  body: {
    display: "grid",
    gridTemplateColumns: "240px 1fr 320px",
    flex: 1,
    overflow: "hidden",
  },
  main: {
    display:       "flex",
    flexDirection: "column",
    borderLeft:    "1px solid #1a1a2e",
    borderRight:   "1px solid #1a1a2e",
  },
}
```

### `frontend/src/components/BeliefGraph.jsx`

```jsx
/**
 * Force-directed graph of agents using D3.js.
 * 
 * Nodes: agents (circles sized by step number)
 * Edges: message flows between agents
 * Edge color: green (consistent) → amber (low contradiction) → red (lethal contradiction)
 * Edge thickness: weighted by number of contradictions on that path
 * 
 * Click on an edge → selects that agent pair → BeliefPanel updates
 * 
 * Live mode: nodes pulse when a new belief is extracted
 * Contradiction detected: edge flashes red, then settles to contradiction color
 */

import { useEffect, useRef } from "react"
import * as d3 from "d3"

export default function BeliefGraph({ sessionId, liveData, onSelectPair }) {
  const svgRef = useRef(null)

  useEffect(() => {
    if (!sessionId) return
    // Fetch session graph data and render D3 force simulation
    // Nodes: {id: agent_name, step: int, beliefCount: int}
    // Links: {source, target, contradictions: int, maxLethality: float}
    renderGraph(svgRef.current, sessionId, onSelectPair)
  }, [sessionId])

  useEffect(() => {
    if (!liveData) return
    // Handle live updates: pulse nodes, flash edges
    handleLiveUpdate(svgRef.current, liveData)
  }, [liveData])

  return (
    <div style={{ flex: 1, padding: "16px", position: "relative" }}>
      <div style={headerStyle}>AGENT BELIEF GRAPH</div>
      <svg
        ref={svgRef}
        style={{ width: "100%", height: "calc(100% - 32px)" }}
      />
    </div>
  )
}

function renderGraph(svgEl, sessionId, onSelectPair) {
  // Full D3 implementation:
  // 1. Fetch /api/sessions/{sessionId}/timeline
  // 2. Build nodes and links from agent steps
  // 3. Color edges by max lethality score on that pair
  //    lethality 0   → #00d4ff (cyan, healthy)
  //    lethality 0.5 → #ffaa00 (amber, watch)
  //    lethality 1.0 → #ff3333 (red, lethal)
  // 4. Set up force simulation
  // 5. Add click handlers on edges → onSelectPair({sender, receiver})
  // 6. Add tooltips showing belief snapshot on node hover
}
```

### `frontend/src/components/BeliefPanel.jsx`

```jsx
/**
 * Side-by-side belief snapshot comparison.
 * 
 * Left column: sender agent's belief
 * Right column: receiver agent's belief
 * 
 * Each belief field shown as a row.
 * If the field has a contradiction: highlight both cells in amber/red
 * with a diff indicator showing overlap score.
 * 
 * Below the comparison: contradiction list for this pair
 * with lethality scores and (if applicable) the intervention that was injected.
 */

export default function BeliefPanel({ sessionId, agentPair }) {
  // Fetch beliefs for the selected agent pair
  // Render side-by-side comparison
  // Highlight contradicting fields
  // Show intervention text if one was injected

  const fields = [
    { key: "task_understanding",    label: "Task Understanding" },
    { key: "format_assumption",     label: "Format Assumption" },
    { key: "dependency_assumption", label: "Dependencies" },
    { key: "state_assumption",      label: "State Assumption" },
  ]

  return (
    <div style={panelStyle}>
      <div style={headerStyle}>BELIEF COMPARISON</div>
      {/* Side-by-side agent names */}
      {/* Four field rows with diff highlighting */}
      {/* Contradiction + intervention detail at bottom */}
    </div>
  )
}
```

---

## 10. Phase 6 — A/B Evaluation Harness

### `evaluation/ab_runner.py`

```python
"""
Runs the controlled A/B experiment:
  - Group A: 200 runs WITHOUT EpistemicGate
  - Group B: 200 runs WITH EpistemicGate active

Exact same tasks, models, agent configs for both groups.
Random task/config assignment, balanced across domains.

Primary metric:    success rate (Group B − Group A)
Secondary metrics: 
  - intervention rate (% of B runs where gate fired)
  - false positive rate (gate fired but run would have succeeded anyway)
  - latency overhead (median extra ms from gate processing)
  - per-domain improvement breakdown
"""

import random
from pipeline.runner import PipelineRunner
from epistemicgate.gate import EpistemicGate
from pipeline.tasks import ALL_TASKS
from pipeline.agents import AGENT_CONFIGS
from tqdm import tqdm

def run_ab_experiment(n_per_group: int = 200):
    # Build balanced task list
    tasks        = (ALL_TASKS * ((n_per_group // len(ALL_TASKS)) + 1))[:n_per_group]
    agent_configs = [AGENT_CONFIGS[3], AGENT_CONFIGS[5], AGENT_CONFIGS[7]]

    # Group A: No gate
    print("=== GROUP A: BASELINE (no EpistemicGate) ===")
    runner_a = PipelineRunner(epistemicgate=None)
    results_a = []
    for i, task in enumerate(tqdm(tasks)):
        config = agent_configs[i % len(agent_configs)]
        run    = runner_a.run(task, config)
        results_a.append(run)

    # Group B: With gate
    print("=== GROUP B: EPISTEMICGATE ACTIVE ===")
    gate     = EpistemicGate(threshold=0.6, mode="intercept")
    runner_b = PipelineRunner(epistemicgate=gate)
    results_b = []
    for i, task in enumerate(tqdm(tasks)):
        config = agent_configs[i % len(agent_configs)]
        run    = runner_b.run(task, config)
        results_b.append(run)

    return compute_metrics(results_a, results_b)
```

### `evaluation/metrics.py`

```python
"""
Compute and print all A/B metrics.
Also saves a full metrics JSON and a markdown report.
"""

def compute_metrics(results_a, results_b) -> dict:
    success_a = sum(r.success for r in results_a) / len(results_a)
    success_b = sum(r.success for r in results_b) / len(results_b)

    improvement         = success_b - success_a
    relative_improvement = improvement / max(1 - success_a, 0.001)

    intervention_rate   = sum(len(r.interventions) > 0 for r in results_b) / len(results_b)

    # False positive: gate fired AND run succeeded (would gate have helped or hurt?)
    false_positives = [
        r for r in results_b
        if r.interventions and r.success
    ]
    fp_rate = len(false_positives) / max(sum(len(r.interventions) > 0 for r in results_b), 1)

    latency_a = [r.total_time_s for r in results_a]
    latency_b = [r.total_time_s for r in results_b]

    import numpy as np
    return {
        "group_a_success_rate"     : round(success_a, 4),
        "group_b_success_rate"     : round(success_b, 4),
        "absolute_improvement"     : round(improvement, 4),
        "relative_improvement"     : round(relative_improvement, 4),
        "intervention_rate"        : round(intervention_rate, 4),
        "false_positive_rate"      : round(fp_rate, 4),
        "median_latency_a_s"       : round(np.median(latency_a), 2),
        "median_latency_b_s"       : round(np.median(latency_b), 2),
        "latency_overhead_s"       : round(np.median(latency_b) - np.median(latency_a), 2),
        "n_per_group"              : len(results_a),
    }
```

---

## 11. Prompts Reference

> All prompts used in the system, in one place for easy tuning.

### Belief Extraction Prompt

```
SYSTEM: You are a belief state extractor for a multi-agent AI pipeline monitor.
Your job is to read an AI agent's output message and extract its implicit assumptions.
Return ONLY valid JSON. No markdown. No explanation. No extra text.

USER:
Extract the implicit beliefs from this agent message.

Return exactly this JSON structure:
{
  "task_understanding": "What does this agent believe the overall task goal is?",
  "format_assumption": "What output format, interface, or structure does this agent assume?",
  "dependency_assumption": "What does this agent assume has already been done by previous agents?",
  "state_assumption": "What does this agent assume about the current system/environment state?"
}

Rules:
- Each field should be a single concrete statement, 10-30 words
- If there is no clear assumption for a field, write "No explicit assumption"
- Do NOT copy text verbatim — extract the underlying assumption

Agent message:
{message}
```

### Contradiction Judge Prompt (for ambiguous cases)

```
You are judging whether two AI agents have contradictory beliefs about the same topic.

Agent A believes (about {field}):
"{belief_a}"

Agent B believes (about {field}):
"{belief_b}"

Are these beliefs CONTRADICTORY (incompatible, would cause conflict if both acted on them)
or CONSISTENT (compatible, different wording of same thing, or complementary)?

Respond ONLY with JSON:
{
  "verdict": "contradictory" or "consistent",
  "confidence": 0.0 to 1.0,
  "reason": "One sentence explanation"
}
```

### Task Evaluator Prompt

```
You are evaluating whether a multi-agent pipeline successfully completed a task.

TASK:
{task_description}

SUCCESS CRITERIA:
{success_criteria}

FINAL OUTPUT:
{final_output}

Score the output honestly. A partial solution scores 0.3-0.6. A wrong-direction
solution (correct technically but solves wrong problem) scores below 0.3.

Return ONLY valid JSON:
{
  "success": true or false,
  "score": 0.0 to 1.0,
  "reasoning": "2-3 sentences explaining the score",
  "failure_type": "wrong_format | wrong_scope | incomplete | incorrect | null"
}
```

### Reconciliation Message Prompt

```
You are EpistemicGate, a consistency enforcer for multi-agent pipelines.

You detected a belief contradiction:
- {sender_agent} believes (about {field}): "{sender_belief}"
- {receiver_agent} assumed (about {field}): "{receiver_belief}"

The authoritative belief is from {sender_agent} since they processed the source context.

Write a SHORT (2-3 sentence) clarification to append to the message being delivered
to {receiver_agent}. The clarification should:
1. State the correct value clearly
2. Ask {receiver_agent} to align with it
3. Not be accusatory or confusing

Write only the clarification text, nothing else.
```

---

## 12. Integration Guide

### AutoGen Integration

```python
"""
Drop-in integration for AutoGen pipelines.
Wrap your ConversableAgent with EpistemicGateAdapter.
"""

import autogen
from epistemicgate.gate import EpistemicGate

class EpistemicGateAdapter:
    """
    Wraps AutoGen's send() to intercept messages.
    Usage:
        gate    = EpistemicGate()
        adapter = EpistemicGateAdapter(gate)
        adapter.patch_group_chat(group_chat)
    """
    def __init__(self, gate: EpistemicGate):
        self.gate    = gate
        self.run_id  = None

    def patch_group_chat(self, group_chat: autogen.GroupChat):
        original_select = group_chat.select_speaker
        original_messages = group_chat.messages

        def patched_append(message, *args, **kwargs):
            # Intercept before appending to chat history
            if isinstance(message, dict) and "content" in message:
                sender   = message.get("name", "unknown")
                content  = message["content"]
                # Extract belief and run gate check
                # (inject reconciliation if needed)
                pass
            return original_messages.append(message, *args, **kwargs)

        # Monkey-patch the messages list append
        # Full implementation: 40 lines
```

### LangGraph Integration

```python
"""
LangGraph integration via a custom node wrapper.
Wrap each node function with epistemicgate_node().
"""

from epistemicgate.gate import EpistemicGate
from functools import wraps

def epistemicgate_node(gate: EpistemicGate, agent_name: str, run_id: str):
    """
    Decorator for LangGraph node functions.
    
    Usage:
        gate = EpistemicGate()
        
        @epistemicgate_node(gate, "Planner", run_id)
        def planner_node(state):
            ...
            return updated_state
    """
    def decorator(fn):
        @wraps(fn)
        def wrapper(state):
            # Pre-check: compare incoming state beliefs with expected
            result = fn(state)
            # Post-check: extract beliefs from result, store for next node
            return result
        return wrapper
    return decorator
```

---

## 13. Demo Script for Hackathon

### Setup Before Demo (Do This 30 Minutes Before)

```bash
# Terminal 1: Start backend
cd epistemicgate
uvicorn backend.main:app --reload --port 8000

# Terminal 2: Start frontend
cd epistemicgate/frontend
npm run dev   # opens on localhost:5173

# Terminal 3: Ready to run demo pipeline
cd epistemicgate
```

### Live Demo Script

**Demo Part 1 — The Problem (45 seconds)**
```python
# Run this in Terminal 3 — NO EpistemicGate
from pipeline.runner import PipelineRunner
from pipeline.tasks import SOFTWARE_ENGINEERING_TASKS
from pipeline.agents import AGENT_CONFIGS

runner = PipelineRunner(epistemicgate=None)
run_A  = runner.run(
    task         = SOFTWARE_ENGINEERING_TASKS[0],  # Task se_001
    agent_config = AGENT_CONFIGS[5],
    run_id       = "DEMO_BASELINE_001"
)
print(f"Success: {run_A.success}")
print(f"Score: {run_A.success_score}")
print(f"Contradictions: {len(run_A.contradictions)}")
```
Show BeliefLens dashboard — all the contradictions visible but no intervention.
Point at the red edges: "These are silent belief contradictions. Nobody caught them."

**Demo Part 2 — EpistemicGate Active (45 seconds)**
```python
# Same task, same config — WITH EpistemicGate
from epistemicgate.gate import EpistemicGate

gate   = EpistemicGate(threshold=0.6, mode="intercept")
runner = PipelineRunner(epistemicgate=gate)
run_B  = runner.run(
    task         = SOFTWARE_ENGINEERING_TASKS[0],
    agent_config = AGENT_CONFIGS[5],
    run_id       = "DEMO_GATE_001"
)
print(f"Success: {run_B.success}")
print(f"Interventions fired: {len(run_B.interventions)}")
```
Show BeliefLens dashboard — contradiction caught, intervention shown, edges turn green.

**Demo Part 3 — The Data (30 seconds)**
Switch to the stats view in BeliefLens:
- "100% of baseline runs had contradictions"
- "Lethal contradictions appear on average 3 steps before failure"
- "EpistemicGate reduced failure rate by X%"

---

## Build Order Summary

```
Day 1-3    schemas/          — Define all dataclasses first
Day 4-6    config/, extraction/, pipeline/tasks, pipeline/agents
Day 7-10   pipeline/runner, pipeline/evaluator, pipeline/logger
Day 11-14  scripts/collect_1000.py — Run overnight experiments
Day 15-17  analysis/ — Lethality analysis, taxonomy, topology
Day 18-20  scripts/train_classifier.py — Train lethality model
Day 21-25  epistemicgate/gate, diff, classifier, intervention
Day 26-28  integrations/ — AutoGen + LangGraph adapters
Day 29-32  backend/ — FastAPI + WebSocket
Day 33-38  frontend/ — React dashboard with D3.js graph
Day 39-42  evaluation/ab_runner.py — Run A/B experiment
Day 43-45  Demo polish + paper outline
```

---

## Key Numbers to Have Ready for Hackathon Judges

From calibration (already collected):
- 100% contradiction rate across 20 runs
- 7.5 contradictions per run average
- 0 extraction failures
- ~38 seconds per 3-agent run

From 1000-run experiment (collect in weeks 3-4):
- Contradiction → failure correlation by field type
- Lethal vs. harmless contradiction distribution
- Position lethality (early vs. late pipeline)

From A/B experiment (collect in weeks 10-11):
- Absolute failure rate reduction
- Intervention rate
- Latency overhead (target: < 500ms)
- False positive rate (target: < 15%)

---

*This document is complete. Hand to Claude with the instruction: "Build this system exactly as specified. Start with schemas/, then config/, then work through the build order in Section 13."*
