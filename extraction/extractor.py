"""
Belief extractor.

Single entry point: BeliefExtractor.extract()

Flow for one agent message
──────────────────────────
1. Call the extraction model with BELIEF_EXTRACTION prompt.
2. Pass raw response to validator.validate().
3. If validation fails → call model again with BELIEF_REPAIR prompt (up to
   MAX_REPAIR_ATTEMPTS times), re-validating after each attempt.
4. Build and return a BeliefSnapshot via validator.build_belief_snapshot().
   extraction_success=False if all attempts failed.

The extractor accepts any object that exposes call_with_retry(model, messages)
so it can share the KeyRotator used by the pipeline runner without holding a
direct Ollama client reference.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional, Protocol, runtime_checkable

from extraction.prompts import (
    BELIEF_EXTRACTION_SYSTEM,
    BELIEF_EXTRACTION_USER,
    BELIEF_REPAIR_USER,
)
from extraction.validator import validate, build_belief_snapshot, ValidationResult

logger = logging.getLogger(__name__)

# Maximum additional LLM calls when the first response fails validation.
MAX_REPAIR_ATTEMPTS = 2


# ── Rotator protocol ──────────────────────────────────────────────────────────

@runtime_checkable
class SupportsCallWithRetry(Protocol):
    """
    Minimal interface required from the key-rotator / API caller.
    PipelineRunner.KeyRotator satisfies this protocol.
    """
    def call_with_retry(self, model: str, messages: list[dict]) -> str:
        ...


# ── Main class ────────────────────────────────────────────────────────────────

class BeliefExtractor:
    """
    Extracts structured belief snapshots from agent messages.

    Args:
        rotator:          An object implementing SupportsCallWithRetry.
                          Typically the KeyRotator from pipeline/runner.py.
        extract_model:    The Ollama model name to use for extraction.
                          Defaults to settings.OLLAMA_EXTRACT_MODEL.
        max_repairs:      How many repair attempts to make after a failed
                          first extraction. Defaults to MAX_REPAIR_ATTEMPTS.
        log_failures:     If True, log a warning for every failed extraction.

    Usage::

        extractor = BeliefExtractor(rotator=key_rotator)
        belief = extractor.extract(
            run_id     = "abc-123",
            agent_name = "Planner",
            step       = 1,
            message    = agent_response_text,
        )
    """

    def __init__(
        self,
        rotator: SupportsCallWithRetry,
        extract_model: Optional[str] = None,
        max_repairs: int = MAX_REPAIR_ATTEMPTS,
        log_failures: bool = True,
    ) -> None:
        if not isinstance(rotator, SupportsCallWithRetry):
            raise TypeError(
                "rotator must implement call_with_retry(model, messages) -> str"
            )

        self._rotator = rotator
        self._max_repairs = max_repairs
        self._log_failures = log_failures

        # Resolve the model name lazily so settings load after dotenv.
        if extract_model is not None:
            self._model = extract_model
        else:
            from config.settings import settings
            self._model = settings.OLLAMA_EXTRACT_MODEL

    # ── Public API ────────────────────────────────────────────────

    def extract(
        self,
        *,
        run_id: str,
        agent_name: str,
        step: int,
        message: str,
        timestamp: Optional[datetime] = None,
    ):
        """
        Extract a BeliefSnapshot from a single agent message.

        Args:
            run_id:      Pipeline run UUID.
            agent_name:  Name of the agent whose message is being analysed.
            step:        1-indexed step number within the pipeline.
            message:     The full text of the agent's output message.
            timestamp:   Override the extraction timestamp (defaults to now).

        Returns:
            A BeliefSnapshot.  Check `.extraction_success` to know whether
            the extraction succeeded or fell back to sentinel values.
        """
        ts = timestamp or datetime.utcnow()

        result = self._attempt_extraction(message)

        if not result.ok:
            result = self._attempt_repairs(message, result)

        if not result.ok and self._log_failures:
            logger.warning(
                "Belief extraction failed | run=%s agent=%s step=%d error=%s",
                run_id, agent_name, step, result.error,
            )

        return build_belief_snapshot(
            result=result,
            run_id=run_id,
            agent_name=agent_name,
            step=step,
            source_message=message,
            extraction_model=self._model,
            timestamp=ts,
        )

    # ── Private helpers ───────────────────────────────────────────

    def _attempt_extraction(self, message: str) -> ValidationResult:
        """
        Make the initial extraction call and validate the response.
        Returns a ValidationResult (ok or not).
        """
        raw = self._call(
            system=BELIEF_EXTRACTION_SYSTEM,
            user=BELIEF_EXTRACTION_USER.format(message=message),
        )
        return validate(raw)

    def _attempt_repairs(
        self,
        original_message: str,
        failed_result: ValidationResult,
    ) -> ValidationResult:
        """
        Attempt up to self._max_repairs additional calls using the repair prompt.

        Each attempt receives the previous raw response so the model can
        correct its own output.

        Returns the first successful ValidationResult, or the last failed one.
        """
        current = failed_result

        for attempt in range(1, self._max_repairs + 1):
            logger.debug(
                "Repair attempt %d/%d — previous error: %s",
                attempt, self._max_repairs, current.error,
            )

            repair_user = BELIEF_REPAIR_USER.format(
                error=current.error or "Unknown error",
                previous_response=current.raw_text,
            )

            # Repair conversation: include the original extraction exchange so
            # the model has context, then the repair instruction.
            raw = self._call_repair(
                original_message=original_message,
                failed_response=current.raw_text,
                repair_prompt=repair_user,
            )

            current = validate(raw)
            if current.ok:
                logger.debug("Repair attempt %d succeeded.", attempt)
                return current

        return current  # All repairs failed — caller handles the sentinel snapshot.

    def _call(self, system: str, user: str) -> str:
        """
        Make a single LLM call with a system + user message pair.
        Delegates to the rotator for key rotation and retry on rate limits.
        """
        messages = [
            {"role": "system",    "content": system},
            {"role": "user",      "content": user},
        ]
        return self._rotator.call_with_retry(model=self._model, messages=messages)

    def _call_repair(
        self,
        original_message: str,
        failed_response: str,
        repair_prompt: str,
    ) -> str:
        """
        Make a repair call with the full conversation history so the model
        understands what went wrong.
        """
        messages = [
            {"role": "system",    "content": BELIEF_EXTRACTION_SYSTEM},
            {"role": "user",      "content": BELIEF_EXTRACTION_USER.format(
                message=original_message
            )},
            {"role": "assistant", "content": failed_response},
            {"role": "user",      "content": repair_prompt},
        ]
        return self._rotator.call_with_retry(model=self._model, messages=messages)
