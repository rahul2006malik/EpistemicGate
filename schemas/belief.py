from pydantic import BaseModel, field_validator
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
    task_understanding: str     # What the agent thinks the task IS
    format_assumption: str      # What output format the agent assumes
    dependency_assumption: str  # What the agent assumes others have done
    state_assumption: str       # What the agent assumes about current state

    # Raw message this was extracted from
    source_message: str
    source_message_truncated: str  # First 500 chars for display

    # Extraction metadata
    extraction_model: str
    extraction_success: bool
    extraction_error: Optional[str] = None

    @field_validator("source_message_truncated", mode="before")
    @classmethod
    def truncate_source(cls, v, info):
        """Auto-populate truncated field from source_message if not provided."""
        if v:
            return v
        source = info.data.get("source_message", "")
        return source[:500]

    @field_validator("step")
    @classmethod
    def step_positive(cls, v):
        if v < 1:
            raise ValueError("step must be >= 1")
        return v

    def is_valid(self) -> bool:
        """True if extraction succeeded and no fields are placeholder values."""
        if not self.extraction_success:
            return False
        placeholder = "EXTRACTION_FAILED"
        return not any(
            placeholder in getattr(self, f)
            for f in (
                "task_understanding",
                "format_assumption",
                "dependency_assumption",
                "state_assumption",
            )
        )

    def to_dict_for_diff(self) -> dict[str, str]:
        """Return the four belief fields as a plain dict for diffing."""
        return {
            "task_understanding": self.task_understanding,
            "format_assumption": self.format_assumption,
            "dependency_assumption": self.dependency_assumption,
            "state_assumption": self.state_assumption,
        }

    model_config = {"json_encoders": {datetime: lambda v: v.isoformat()}}
