"""
Automated success/failure evaluator for pipeline runs.

Uses an LLM judge to assess whether the final output satisfies the task's
success criteria. Returns structured evaluation with score and reasoning.

The evaluator is deliberately separate from the pipeline agents to avoid
bias — it uses a different prompt structure and evaluates outcomes, not process.
"""

from __future__ import annotations

import json
import logging
import re
from typing import TYPE_CHECKING, Optional, Protocol, runtime_checkable

if TYPE_CHECKING:
    from schemas.run import AgentStep

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# Evaluator Prompt
# ══════════════════════════════════════════════════════════════════════════════

EVALUATOR_SYSTEM = """You are an objective evaluator for multi-agent AI pipeline outputs.
Your job is to assess whether the final output satisfies the task's success criteria.
Be fair but rigorous. Partial solutions get partial scores.
Return ONLY valid JSON. No markdown. No explanation outside the JSON."""

EVALUATOR_USER = """Evaluate whether this pipeline output satisfies the success criteria.

TASK DESCRIPTION:
{task_description}

SUCCESS CRITERIA:
{success_criteria}

FINAL OUTPUT PRODUCED:
{final_output}

SCORING GUIDE:
- 0.0–0.2: Complete failure, wrong direction, or no meaningful output
- 0.2–0.4: Attempted but fundamentally wrong approach or major errors
- 0.4–0.6: Partial solution with significant gaps or issues
- 0.6–0.8: Mostly correct with minor issues or missing features
- 0.8–1.0: Fully satisfies criteria, production-quality

Return exactly this JSON structure:
{{
  "success": true or false,
  "score": 0.0 to 1.0,
  "reasoning": "2-3 sentences explaining your assessment",
  "failure_type": "wrong_format" | "wrong_scope" | "incomplete" | "incorrect" | null
}}

failure_type meanings:
- wrong_format: Output structure doesn't match what was requested
- wrong_scope: Solves a different problem than what was asked
- incomplete: Missing major components or functionality
- incorrect: Contains bugs or factual errors
- null: Use when success=true

Be honest. Don't inflate scores."""


# ══════════════════════════════════════════════════════════════════════════════
# Rotator Protocol
# ══════════════════════════════════════════════════════════════════════════════

@runtime_checkable
class SupportsCallWithRetry(Protocol):
    """Interface for LLM callers with retry logic."""
    def call_with_retry(self, model: str, messages: list[dict]) -> str:
        ...


# ══════════════════════════════════════════════════════════════════════════════
# Evaluation Result
# ══════════════════════════════════════════════════════════════════════════════

class EvaluationResult:
    """Container for evaluation results with validation."""
    
    VALID_FAILURE_TYPES = {"wrong_format", "wrong_scope", "incomplete", "incorrect", None}
    
    def __init__(
        self,
        success: bool,
        score: float,
        reasoning: str,
        failure_type: Optional[str] = None,
    ):
        self.success = success
        self.score = max(0.0, min(1.0, score))  # Clamp to [0, 1]
        self.reasoning = reasoning
        self.failure_type = failure_type if failure_type in self.VALID_FAILURE_TYPES else None
        
        # Consistency check
        if self.success and self.failure_type is not None:
            self.failure_type = None
        if not self.success and self.score > 0.6:
            # Evaluator marked as failure but high score — trust the success flag
            self.score = min(self.score, 0.5)

    def to_tuple(self) -> tuple[bool, float, str, Optional[str]]:
        """Return (success, score, reasoning, failure_type) tuple."""
        return (self.success, self.score, self.reasoning, self.failure_type)

    def __repr__(self) -> str:
        return (
            f"EvaluationResult(success={self.success}, score={self.score:.2f}, "
            f"failure_type={self.failure_type!r})"
        )


# ══════════════════════════════════════════════════════════════════════════════
# Main Evaluator
# ══════════════════════════════════════════════════════════════════════════════

class PipelineEvaluator:
    """
    Evaluates pipeline outputs against success criteria.
    
    Args:
        rotator: An object implementing SupportsCallWithRetry for LLM calls.
        eval_model: Model name to use for evaluation. Defaults to settings.OLLAMA_EVAL_MODEL.
        max_output_chars: Maximum characters of final output to include (truncates if longer).
    """
    
    def __init__(
        self,
        rotator: SupportsCallWithRetry,
        eval_model: Optional[str] = None,
        max_output_chars: int = 3000,
    ):
        if not isinstance(rotator, SupportsCallWithRetry):
            raise TypeError("rotator must implement call_with_retry(model, messages)")
        
        self._rotator = rotator
        self._max_output = max_output_chars
        
        if eval_model is not None:
            self._model = eval_model
        else:
            from config.settings import settings
            self._model = settings.OLLAMA_EVAL_MODEL

    def evaluate(
        self,
        task: dict,
        steps: list["AgentStep"],
    ) -> EvaluationResult:
        """
        Evaluate a completed pipeline run.
        
        Args:
            task: Task dict with 'description' and 'success_criteria'
            steps: List of AgentStep objects from the pipeline run
            
        Returns:
            EvaluationResult with success, score, reasoning, and failure_type
        """
        if not steps:
            return EvaluationResult(
                success=False,
                score=0.0,
                reasoning="No steps completed. Pipeline produced no output.",
                failure_type="incomplete",
            )

        final_output = steps[-1].response
        if len(final_output) > self._max_output:
            final_output = final_output[:self._max_output] + "\n\n[... truncated ...]"

        prompt = EVALUATOR_USER.format(
            task_description=task.get("description", "No description provided"),
            success_criteria=task.get("success_criteria", "No criteria specified"),
            final_output=final_output,
        )

        try:
            response = self._rotator.call_with_retry(
                model=self._model,
                messages=[
                    {"role": "system", "content": EVALUATOR_SYSTEM},
                    {"role": "user", "content": prompt},
                ],
            )
            return self._parse_response(response)
        
        except Exception as e:
            logger.warning("Evaluator LLM call failed: %s", e)
            return EvaluationResult(
                success=False,
                score=0.0,
                reasoning=f"Evaluation failed due to error: {str(e)[:200]}",
                failure_type=None,
            )

    def _parse_response(self, raw: str) -> EvaluationResult:
        """Parse LLM response into EvaluationResult."""
        # Strip markdown fences if present
        cleaned = raw.strip()
        cleaned = re.sub(r"^```(?:json)?\s*\n?", "", cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r"\n?```\s*$", "", cleaned, flags=re.MULTILINE)
        
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            # Try to extract JSON from response
            match = re.search(r"\{[\s\S]*\}", cleaned)
            if match:
                try:
                    data = json.loads(match.group())
                except json.JSONDecodeError:
                    return self._fallback_result(raw)
            else:
                return self._fallback_result(raw)

        # Extract fields with defaults
        success = data.get("success", False)
        score = data.get("score", 0.0)
        reasoning = data.get("reasoning", "No reasoning provided")
        failure_type = data.get("failure_type")
        
        # Type coercion
        if isinstance(success, str):
            success = success.lower() in ("true", "yes", "1")
        if isinstance(score, str):
            try:
                score = float(score)
            except ValueError:
                score = 0.5 if success else 0.0
        
        return EvaluationResult(
            success=bool(success),
            score=float(score),
            reasoning=str(reasoning),
            failure_type=failure_type,
        )

    def _fallback_result(self, raw: str) -> EvaluationResult:
        """Generate fallback result when parsing fails."""
        # Try to infer success from raw text
        raw_lower = raw.lower()
        if "success" in raw_lower and "true" in raw_lower:
            return EvaluationResult(
                success=True,
                score=0.7,
                reasoning=f"Evaluation parsing failed but response suggests success. Raw: {raw[:200]}",
                failure_type=None,
            )
        return EvaluationResult(
            success=False,
            score=0.3,
            reasoning=f"Evaluation parsing failed. Raw response: {raw[:200]}",
            failure_type=None,
        )


# ══════════════════════════════════════════════════════════════════════════════
# Convenience Function
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_run(
    task: dict,
    steps: list["AgentStep"],
    rotator: SupportsCallWithRetry,
) -> tuple[bool, float, str, Optional[str]]:
    """
    Convenience function to evaluate a pipeline run.
    
    Args:
        task: Task definition dict
        steps: List of AgentStep objects
        rotator: LLM caller with retry logic
        
    Returns:
        Tuple of (success, score, reasoning, failure_type)
    """
    evaluator = PipelineEvaluator(rotator)
    result = evaluator.evaluate(task, steps)
    return result.to_tuple()
