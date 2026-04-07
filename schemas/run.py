from pydantic import BaseModel, field_validator, model_validator
from typing import Optional
from datetime import datetime

from .belief import BeliefSnapshot
from .contradiction import Contradiction
from .intervention import Intervention


VALID_DOMAINS = {"software_engineering", "research", "data_analysis"}

VALID_FAILURE_TYPES = {
    "wrong_format",
    "wrong_scope",
    "incomplete",
    "incorrect",
    None,
}


class AgentStep(BaseModel):
    """
    Record of a single agent's execution within a pipeline run.
    """

    agent_name: str
    step: int
    prompt: str           # First 500 chars of the prompt sent to this agent
    response: str         # Full response
    response_truncated: str  # First 500 chars for display / storage
    belief: Optional[BeliefSnapshot] = None
    latency_ms: int
    key_used: int         # Which Ollama key was used (1-indexed)

    @field_validator("step")
    @classmethod
    def step_positive(cls, v):
        if v < 1:
            raise ValueError("step must be >= 1")
        return v

    @field_validator("latency_ms")
    @classmethod
    def latency_non_negative(cls, v):
        if v < 0:
            raise ValueError("latency_ms must be >= 0")
        return v

    @field_validator("response_truncated", mode="before")
    @classmethod
    def auto_truncate(cls, v, info):
        if v:
            return v
        response = info.data.get("response", "")
        return response[:500]

    @property
    def has_valid_belief(self) -> bool:
        return self.belief is not None and self.belief.is_valid()


class PipelineRun(BaseModel):
    """
    Complete record of one pipeline run. Written to SQLite on completion.
    """

    # Identity
    run_id: str            # UUID
    timestamp: datetime
    task_domain: str       # "software_engineering" | "research" | "data_analysis"
    task_variant: int      # Which specific task within the domain (1-indexed)
    agent_count: int       # 3, 5, or 7
    model: str
    epistemicgate_active: bool  # True for B runs in A/B experiment

    # Execution
    steps: list[AgentStep]
    contradictions: list[Contradiction]
    interventions: list[Intervention]  # Empty if epistemicgate_active=False

    # Outcome
    success: bool
    success_score: float           # 0–1 quality score from evaluator
    failure_step: Optional[int] = None   # Which step introduced the root error
    failure_type: Optional[str] = None   # Category of failure
    evaluator_reasoning: str

    # Timing & infra
    total_time_s: float
    key_rotations: int
    errors: list[str]

    # ── Validators ────────────────────────────────────────────────

    @field_validator("task_domain")
    @classmethod
    def valid_domain(cls, v):
        if v not in VALID_DOMAINS:
            raise ValueError(f"task_domain must be one of {VALID_DOMAINS}, got '{v}'")
        return v

    @field_validator("agent_count")
    @classmethod
    def valid_agent_count(cls, v):
        if v not in {3, 5, 7}:
            raise ValueError(f"agent_count must be 3, 5, or 7, got {v}")
        return v

    @field_validator("success_score")
    @classmethod
    def score_in_range(cls, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"success_score must be in [0, 1], got {v}")
        return round(v, 6)

    @field_validator("failure_type")
    @classmethod
    def valid_failure_type(cls, v):
        if v not in VALID_FAILURE_TYPES:
            raise ValueError(
                f"failure_type must be one of {VALID_FAILURE_TYPES}, got '{v}'"
            )
        return v

    @field_validator("task_variant")
    @classmethod
    def variant_positive(cls, v):
        if v < 1:
            raise ValueError("task_variant must be >= 1")
        return v

    @model_validator(mode="after")
    def failure_fields_consistent(self):
        """If success=False, failure_type should be set (warn if missing)."""
        if not self.success and self.failure_type is None:
            # Not a hard error — evaluator may have omitted it
            pass
        if self.success and self.failure_step is not None:
            raise ValueError("failure_step should be None on a successful run")
        return self

    @model_validator(mode="after")
    def steps_match_agent_count(self):
        """
        Step count should be <= agent_count.
        Fewer steps are allowed (pipeline may have aborted early).
        """
        if len(self.steps) > self.agent_count:
            raise ValueError(
                f"steps ({len(self.steps)}) exceeds agent_count ({self.agent_count})"
            )
        return self

    # ── Computed helpers ──────────────────────────────────────────

    @property
    def completed(self) -> bool:
        """True if the pipeline ran to the final agent without aborting."""
        return len(self.steps) == self.agent_count

    @property
    def lethal_contradiction_count(self) -> int:
        return sum(1 for c in self.contradictions if c.is_lethal)

    @property
    def intervention_count(self) -> int:
        return len(self.interventions)

    @property
    def belief_extraction_rate(self) -> float:
        """Fraction of steps that produced a valid belief snapshot."""
        if not self.steps:
            return 0.0
        return sum(1 for s in self.steps if s.has_valid_belief) / len(self.steps)

    def contradiction_summary(self) -> dict:
        from collections import Counter
        field_counts = Counter(c.field.value for c in self.contradictions)
        severity_counts = Counter(c.severity.value for c in self.contradictions)
        return {
            "total": len(self.contradictions),
            "lethal": self.lethal_contradiction_count,
            "by_field": dict(field_counts),
            "by_severity": dict(severity_counts),
        }

    def to_log_line(self) -> str:
        """Compact one-liner for CLI output."""
        gate = "GATE" if self.epistemicgate_active else "BASE"
        result = "✓" if self.success else "✗"
        return (
            f"[{gate}] {result} run_id={self.run_id[:8]}… "
            f"domain={self.task_domain} agents={self.agent_count} "
            f"score={self.success_score:.2f} "
            f"contradictions={len(self.contradictions)} "
            f"interventions={self.intervention_count} "
            f"time={self.total_time_s:.1f}s"
        )

    model_config = {"json_encoders": {datetime: lambda v: v.isoformat()}}
