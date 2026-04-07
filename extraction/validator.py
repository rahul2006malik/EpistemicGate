"""
Belief extraction validator.

Responsibilities:
  1. Parse raw LLM output into a dict (handles JSON fences, whitespace, etc.)
  2. Validate that all four required fields are present and non-empty.
  3. Sanitise each field value (strip, truncate, replace blanks with fallback).
  4. Decide whether the extraction succeeded or needs a repair call.
  5. Build the final BeliefSnapshot (or a failed one) from validated data.

This module is intentionally stateless — it holds no reference to the LLM
client. Retry / repair calls are orchestrated by extractor.py, which passes
the repaired text back through here.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

# Sentinel written into belief fields when extraction completely failed.
EXTRACTION_FAILED = "EXTRACTION_FAILED"

# The four fields every BeliefSnapshot must contain.
REQUIRED_FIELDS = (
    "task_understanding",
    "format_assumption",
    "dependency_assumption",
    "state_assumption",
)

# Maximum characters kept per belief field.
MAX_FIELD_CHARS = 500


@dataclass
class ValidationResult:
    """
    Intermediate result produced by the validator.

    ok          — True if all four fields parsed and are non-empty / non-sentinel.
    data        — The sanitised field dict (always has all four keys, even on failure).
    error       — Human-readable parse/validation error, or None on success.
    raw_text    — The raw LLM output that was validated (useful for repair prompts).
    """
    ok: bool
    data: dict[str, str]
    error: Optional[str]
    raw_text: str


# ── Public API ────────────────────────────────────────────────────────────────

def validate(raw_text: str) -> ValidationResult:
    """
    Parse and validate a raw LLM response into a belief field dict.

    Args:
        raw_text: The raw string returned by the LLM (may contain markdown fences,
                  leading/trailing whitespace, etc.).

    Returns:
        ValidationResult with ok=True and a clean data dict on success,
        or ok=False with an error message and a best-effort data dict on failure.
    """
    # Step 1: strip markdown fences and whitespace
    cleaned = _strip_fences(raw_text.strip())

    # Step 2: parse JSON
    parsed, parse_error = _parse_json(cleaned)
    if parse_error:
        return ValidationResult(
            ok=False,
            data=_empty_fields(),
            error=f"JSON parse error: {parse_error}",
            raw_text=raw_text,
        )

    # Step 3: check all required fields are present
    missing = [f for f in REQUIRED_FIELDS if f not in parsed]
    if missing:
        return ValidationResult(
            ok=False,
            data=_best_effort(parsed),
            error=f"Missing fields: {missing}",
            raw_text=raw_text,
        )

    # Step 4: sanitise each field value
    sanitised, field_error = _sanitise_fields(parsed)
    if field_error:
        return ValidationResult(
            ok=False,
            data=sanitised,
            error=field_error,
            raw_text=raw_text,
        )

    return ValidationResult(ok=True, data=sanitised, error=None, raw_text=raw_text)


def build_belief_snapshot(
    *,
    result: ValidationResult,
    run_id: str,
    agent_name: str,
    step: int,
    source_message: str,
    extraction_model: str,
    timestamp: Optional[datetime] = None,
):
    """
    Construct a BeliefSnapshot from a ValidationResult.

    Imports BeliefSnapshot lazily to avoid circular imports when this
    module is used during schema construction.

    Args:
        result:           The ValidationResult produced by validate().
        run_id:           Pipeline run UUID.
        agent_name:       Name of the agent whose message was extracted.
        step:             1-indexed step number within the pipeline.
        source_message:   The full agent message that was extracted from.
        extraction_model: Name of the model used for extraction.
        timestamp:        Extraction time; defaults to datetime.utcnow().

    Returns:
        A BeliefSnapshot (valid or failed, indicated by extraction_success).
    """
    from schemas.belief import BeliefSnapshot  # local import — avoids circular deps

    ts = timestamp or datetime.utcnow()
    data = result.data if result.ok else _failed_fields()

    return BeliefSnapshot(
        run_id=run_id,
        agent_name=agent_name,
        step=step,
        timestamp=ts,
        task_understanding=data["task_understanding"],
        format_assumption=data["format_assumption"],
        dependency_assumption=data["dependency_assumption"],
        state_assumption=data["state_assumption"],
        source_message=source_message,
        source_message_truncated=source_message[:500],
        extraction_model=extraction_model,
        extraction_success=result.ok,
        extraction_error=result.error,
    )


# ── Private helpers ───────────────────────────────────────────────────────────

def _strip_fences(text: str) -> str:
    """
    Remove common markdown code fences from LLM output.

    Handles:
      ```json ... ```
      ``` ... ```
      `{ ... }`   (inline)
    """
    # Multi-line fences
    text = re.sub(r"^```(?:json)?\s*\n?", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n?```\s*$", "", text, flags=re.MULTILINE)
    # Inline backtick wrapper
    text = re.sub(r"^`(.+)`$", r"\1", text.strip())
    return text.strip()


def _parse_json(text: str) -> tuple[dict, Optional[str]]:
    """
    Attempt to parse text as JSON.

    First tries the full text; if that fails, looks for the first {...} block.

    Returns:
        (parsed_dict, None)         on success
        ({},          error_string) on failure
    """
    try:
        return json.loads(text), None
    except json.JSONDecodeError as first_err:
        # Try to extract a JSON object via regex
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            try:
                return json.loads(match.group()), None
            except json.JSONDecodeError:
                pass
        return {}, str(first_err)


def _sanitise_fields(raw: dict) -> tuple[dict[str, str], Optional[str]]:
    """
    Sanitise each of the four required belief fields.

    Rules:
      - Cast to str and strip whitespace.
      - Truncate to MAX_FIELD_CHARS characters.
      - Replace empty / whitespace-only values with "No explicit assumption".
      - Reject if value is still a non-string type after casting.

    Returns:
        (sanitised_dict, None)         on success
        (best_effort_dict, error_msg)  on failure
    """
    sanitised: dict[str, str] = {}
    errors: list[str] = []

    for field in REQUIRED_FIELDS:
        value = raw.get(field, "")
        # Ensure string
        if not isinstance(value, str):
            try:
                value = str(value)
            except Exception:
                errors.append(f"Field '{field}' is not convertible to string")
                sanitised[field] = EXTRACTION_FAILED
                continue

        value = value.strip()

        # Reject sentinel leakage from model
        if value.upper() in {"EXTRACTION_FAILED", "N/A", "NONE", "NULL", ""}:
            value = "No explicit assumption"

        # Truncate
        if len(value) > MAX_FIELD_CHARS:
            value = value[:MAX_FIELD_CHARS].rstrip() + "…"

        sanitised[field] = value

    if errors:
        return sanitised, "; ".join(errors)

    return sanitised, None


def _empty_fields() -> dict[str, str]:
    """All four fields set to EXTRACTION_FAILED sentinel."""
    return {f: EXTRACTION_FAILED for f in REQUIRED_FIELDS}


def _failed_fields() -> dict[str, str]:
    """Alias of _empty_fields — used to make call-site intent clearer."""
    return _empty_fields()


def _best_effort(raw: dict) -> dict[str, str]:
    """
    Return whatever fields are present, filling missing ones with the sentinel.
    Used when the JSON parsed but some fields were absent.
    """
    result: dict[str, str] = {}
    for f in REQUIRED_FIELDS:
        val = raw.get(f, EXTRACTION_FAILED)
        result[f] = str(val).strip() or EXTRACTION_FAILED
    return result
