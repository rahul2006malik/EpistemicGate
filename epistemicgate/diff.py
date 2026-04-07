"""
Belief diff engine for EpistemicGate.

Computes contradiction scores between agent belief snapshots using:
  1. Lexical overlap (Jaccard similarity on tokenized text)
  2. Semantic similarity (sentence-transformers cosine similarity)
  3. Combined weighted score

Contradictions are flagged when both scores fall below configured thresholds.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Optional

from config.settings import settings
from schemas.contradiction import (
    Contradiction,
    ContradictionField,
    ContradictionSeverity,
)

if TYPE_CHECKING:
    from schemas.belief import BeliefSnapshot
    from schemas.run import AgentStep

logger = logging.getLogger(__name__)

# The four belief fields we compare
BELIEF_FIELDS = [
    ContradictionField.TASK_UNDERSTANDING,
    ContradictionField.FORMAT_ASSUMPTION,
    ContradictionField.DEPENDENCY_ASSUMPTION,
    ContradictionField.STATE_ASSUMPTION,
]


class BeliefDiff:
    """
    Computes belief contradictions between agent pairs.
    
    Uses a combination of lexical and semantic similarity to detect
    when two agents have incompatible beliefs about the same aspect
    of the shared task.
    """

    def __init__(
        self,
        lexical_threshold: Optional[float] = None,
        semantic_threshold: Optional[float] = None,
        lexical_weight: float = 0.4,
        semantic_weight: float = 0.6,
    ):
        """
        Initialize the diff engine.
        
        Args:
            lexical_threshold: Below this Jaccard score = potential contradiction.
                               Defaults to settings.LEXICAL_THRESHOLD.
            semantic_threshold: Below this cosine score = potential contradiction.
                                Defaults to settings.SEMANTIC_THRESHOLD.
            lexical_weight: Weight for lexical score in combined score.
            semantic_weight: Weight for semantic score in combined score.
        """
        self.lexical_threshold = lexical_threshold or settings.LEXICAL_THRESHOLD
        self.semantic_threshold = semantic_threshold or settings.SEMANTIC_THRESHOLD
        self.lexical_weight = lexical_weight
        self.semantic_weight = semantic_weight
        
        # Lazy-load the embedding model
        self._embedder = None

    @property
    def embedder(self):
        """Lazy-load sentence transformer model."""
        if self._embedder is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._embedder = SentenceTransformer("all-MiniLM-L6-v2")
                logger.info("Loaded sentence-transformers model")
            except ImportError:
                logger.warning(
                    "sentence-transformers not installed. "
                    "Semantic similarity will fall back to lexical only."
                )
                self._embedder = False  # Mark as unavailable
        return self._embedder

    def diff_pair(
        self,
        run_id: str,
        sender: str,
        receiver: str,
        sender_belief: "BeliefSnapshot",
        recv_belief: "BeliefSnapshot",
        step_position: int,
        total_steps: int,
    ) -> list[Contradiction]:
        """
        Compare beliefs between two agents and return any contradictions.
        
        Args:
            run_id: Pipeline run ID
            sender: Name of the sending agent
            receiver: Name of the receiving agent
            sender_belief: Belief snapshot from sender
            recv_belief: Belief snapshot from receiver
            step_position: Which handoff this is (1-indexed)
            total_steps: Total steps in the pipeline
            
        Returns:
            List of Contradiction objects (may be empty if no contradictions)
        """
        contradictions = []

        for field in BELIEF_FIELDS:
            # Get the belief values for this field
            sender_val = getattr(sender_belief, field.value, "")
            recv_val = getattr(recv_belief, field.value, "")

            # Skip if either is empty or failed extraction
            if not sender_val or not recv_val:
                continue
            if "EXTRACTION_FAILED" in sender_val or "EXTRACTION_FAILED" in recv_val:
                continue
            if sender_val == "No explicit assumption" or recv_val == "No explicit assumption":
                continue

            # Compute similarity scores
            lexical = self._lexical_overlap(sender_val, recv_val)
            semantic = self._semantic_similarity(sender_val, recv_val)
            combined = (self.lexical_weight * lexical) + (self.semantic_weight * semantic)

            # Check if this is a contradiction
            # Both scores must be below thresholds to flag as contradiction
            if lexical >= self.lexical_threshold and semantic >= self.semantic_threshold:
                continue  # Beliefs are consistent enough

            # Determine severity based on combined score
            if combined < 0.10:
                severity = ContradictionSeverity.HIGH
            elif combined < 0.20:
                severity = ContradictionSeverity.MEDIUM
            else:
                severity = ContradictionSeverity.LOW

            contradiction = Contradiction(
                run_id=run_id,
                contradiction_id=str(uuid.uuid4()),
                timestamp=datetime.now(timezone.utc),
                sender_agent=sender,
                receiver_agent=receiver,
                step_position=step_position,
                total_steps=total_steps,
                field=field,
                sender_belief=sender_val,
                receiver_belief=recv_val,
                lexical_overlap=round(lexical, 4),
                semantic_similarity=round(semantic, 4),
                combined_score=round(combined, 4),
                severity=severity,
            )
            contradictions.append(contradiction)

            logger.debug(
                "Contradiction detected: %s->%s on %s (combined=%.3f)",
                sender, receiver, field.value, combined
            )

        return contradictions

    def diff_all_steps(
        self,
        run_id: str,
        steps: list["AgentStep"],
    ) -> list[Contradiction]:
        """
        Detect contradictions across all consecutive step pairs in a run.
        
        Args:
            run_id: Pipeline run ID
            steps: List of AgentStep objects from the run
            
        Returns:
            List of all contradictions found
        """
        all_contradictions = []
        total_steps = len(steps)

        for i in range(len(steps) - 1):
            current_step = steps[i]
            next_step = steps[i + 1]

            # Skip if either step lacks a valid belief
            if current_step.belief is None or next_step.belief is None:
                continue
            if not current_step.belief.extraction_success or not next_step.belief.extraction_success:
                continue

            contradictions = self.diff_pair(
                run_id=run_id,
                sender=current_step.agent_name,
                receiver=next_step.agent_name,
                sender_belief=current_step.belief,
                recv_belief=next_step.belief,
                step_position=i + 1,
                total_steps=total_steps,
            )
            all_contradictions.extend(contradictions)

        logger.info(
            "Run %s: found %d contradictions across %d steps",
            run_id[:8], len(all_contradictions), total_steps
        )

        return all_contradictions

    def _lexical_overlap(self, text_a: str, text_b: str) -> float:
        """
        Compute Jaccard similarity between two texts.
        
        Returns a score in [0, 1] where 1 = identical word sets.
        """
        # Tokenize: lowercase, split on whitespace
        words_a = set(text_a.lower().split())
        words_b = set(text_b.lower().split())

        if not words_a or not words_b:
            return 0.0

        intersection = len(words_a & words_b)
        union = len(words_a | words_b)

        return intersection / union if union > 0 else 0.0

    def _semantic_similarity(self, text_a: str, text_b: str) -> float:
        """
        Compute cosine similarity between sentence embeddings.
        
        Returns a score in [0, 1] where 1 = identical meaning.
        Falls back to lexical overlap if sentence-transformers unavailable.
        """
        if self.embedder is False:
            # Fall back to lexical if embedder not available
            return self._lexical_overlap(text_a, text_b)

        try:
            from sentence_transformers import util
            
            embeddings = self.embedder.encode(
                [text_a, text_b],
                convert_to_tensor=True,
            )
            similarity = util.cos_sim(embeddings[0], embeddings[1])
            return float(similarity.item())
        
        except Exception as e:
            logger.warning("Semantic similarity failed: %s", e)
            return self._lexical_overlap(text_a, text_b)


def compute_contradiction_stats(contradictions: list[Contradiction]) -> dict:
    """
    Compute summary statistics for a list of contradictions.
    
    Args:
        contradictions: List of Contradiction objects
        
    Returns:
        Dict with counts by field, severity, etc.
    """
    if not contradictions:
        return {
            "total": 0,
            "by_field": {},
            "by_severity": {},
            "avg_combined_score": None,
        }

    from collections import Counter

    field_counts = Counter(c.field.value for c in contradictions)
    severity_counts = Counter(c.severity.value for c in contradictions)
    avg_score = sum(c.combined_score for c in contradictions) / len(contradictions)

    return {
        "total": len(contradictions),
        "by_field": dict(field_counts),
        "by_severity": dict(severity_counts),
        "avg_combined_score": round(avg_score, 4),
    }
