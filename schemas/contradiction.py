from pydantic import BaseModel, field_validator, model_validator
from typing import Optional
from datetime import datetime
from enum import Enum


class ContradictionField(str, Enum):
    TASK_UNDERSTANDING    = "task_understanding"
    FORMAT_ASSUMPTION     = "format_assumption"
    DEPENDENCY_ASSUMPTION = "dependency_assumption"
    STATE_ASSUMPTION      = "state_assumption"


class ContradictionSeverity(str, Enum):
    LOW    = "low"     # overlap 0.20–0.30 — minor wording differences
    MEDIUM = "medium"  # overlap 0.10–0.20 — different emphasis
    HIGH   = "high"    # overlap 0.00–0.10 — clearly incompatible


class LethalityLabel(str, Enum):
    LETHAL   = "lethal"
    HARMLESS = "harmless"
    UNKNOWN  = "unknown"


class Contradiction(BaseModel):
    """
    A detected belief contradiction between two consecutive agents.
    """

    # Identity
    run_id: str
    contradiction_id: str  # UUID
    timestamp: datetime

    # Which agents
    sender_agent: str
    receiver_agent: str
    step_position: int    # Which handoff in the pipeline (1-indexed)
    total_steps: int      # Total steps in pipeline

    # What contradicted
    field: ContradictionField
    sender_belief: str
    receiver_belief: str

    # Scoring
    lexical_overlap: float      # Jaccard similarity 0–1
    semantic_similarity: float  # Cosine similarity 0–1
    combined_score: float       # Weighted combination
    severity: ContradictionSeverity

    # Lethality (filled by classifier after training)
    lethality_score: Optional[float] = None  # 0–1, higher = more likely fatal
    lethality_label: Optional[LethalityLabel] = None

    # Did this contradiction correlate with final failure?
    # Filled in during Phase 2 analysis
    correlated_with_failure: Optional[bool] = None

    # ── Validators ────────────────────────────────────────────────

    @field_validator("lexical_overlap", "semantic_similarity", "combined_score")
    @classmethod
    def score_in_range(cls, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"Score must be in [0, 1], got {v}")
        return round(v, 6)

    @field_validator("lethality_score")
    @classmethod
    def lethality_in_range(cls, v):
        if v is not None and not 0.0 <= v <= 1.0:
            raise ValueError(f"lethality_score must be in [0, 1], got {v}")
        return v

    @field_validator("step_position")
    @classmethod
    def step_position_positive(cls, v):
        if v < 1:
            raise ValueError("step_position must be >= 1")
        return v

    @model_validator(mode="after")
    def step_position_within_total(self):
        if self.step_position > self.total_steps:
            raise ValueError(
                f"step_position ({self.step_position}) cannot exceed "
                f"total_steps ({self.total_steps})"
            )
        return self

    # ── Computed helpers ──────────────────────────────────────────

    @property
    def relative_position(self) -> float:
        """Normalised pipeline position in [0, 1]."""
        return self.step_position / max(self.total_steps, 1)

    @property
    def is_lethal(self) -> bool:
        return self.lethality_label == LethalityLabel.LETHAL

    @property
    def agent_pair(self) -> str:
        return f"{self.sender_agent}→{self.receiver_agent}"

    def summary(self) -> str:
        return (
            f"[{self.severity.upper()}] {self.agent_pair} "
            f"contradicts on '{self.field.value}' "
            f"(combined={self.combined_score:.3f}, "
            f"lethality={self.lethality_score or 'unknown'})"
        )

    model_config = {"json_encoders": {datetime: lambda v: v.isoformat()}}
