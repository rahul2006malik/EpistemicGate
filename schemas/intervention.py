from pydantic import BaseModel, field_validator
from typing import Optional
from datetime import datetime
from enum import Enum


class InterventionMode(str, Enum):
    SOFT_CLARIFICATION    = "soft_clarification"    # Append context, let agent decide
    HARD_CORRECTION       = "hard_correction"        # Replace belief directly
    ORCHESTRATOR_ESCALATE = "orchestrator_escalate"  # Flag for human review


class Intervention(BaseModel):
    """
    An intervention injected by EpistemicGate to resolve a contradiction.
    """

    # Identity
    run_id: str
    intervention_id: str    # UUID
    contradiction_id: str   # Which contradiction triggered this
    timestamp: datetime

    # What was done
    mode: InterventionMode
    injected_message: str   # The full message delivered to the target agent
    target_agent: str       # Which agent received the intervention

    # Outcome (filled after pipeline continues)
    resolved: Optional[bool] = None       # Did the agent update its belief?
    post_intervention_belief: Optional[dict] = None  # Updated belief snapshot fields
    post_overlap_score: Optional[float] = None       # Did consistency improve?

    # ── Validators ────────────────────────────────────────────────

    @field_validator("post_overlap_score")
    @classmethod
    def overlap_in_range(cls, v):
        if v is not None and not 0.0 <= v <= 1.0:
            raise ValueError(f"post_overlap_score must be in [0, 1], got {v}")
        return v

    @field_validator("injected_message")
    @classmethod
    def message_not_empty(cls, v):
        if not v or not v.strip():
            raise ValueError("injected_message cannot be empty")
        return v

    # ── Computed helpers ──────────────────────────────────────────

    @property
    def is_resolved(self) -> bool:
        return self.resolved is True

    @property
    def resolution_unknown(self) -> bool:
        return self.resolved is None

    def outcome_summary(self) -> str:
        if self.resolved is None:
            status = "outcome unknown"
        elif self.resolved:
            score = (
                f", post_overlap={self.post_overlap_score:.3f}"
                if self.post_overlap_score is not None
                else ""
            )
            status = f"resolved{score}"
        else:
            status = "unresolved"
        return (
            f"[{self.mode.value}] → {self.target_agent}: {status}"
        )

    model_config = {"json_encoders": {datetime: lambda v: v.isoformat()}}
