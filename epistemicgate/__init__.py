"""
EpistemicGate Core Module

Currently provides:
  - BeliefDiff: Contradiction detection between agent beliefs

Future additions (Phase 3):
  - EpistemicGate: Main intervention class
  - LethalityClassifier: XGBoost-based contradiction classifier
  - InterventionEngine: Reconciliation message generator
"""

from .diff import BeliefDiff, compute_contradiction_stats

__all__ = [
    "BeliefDiff",
    "compute_contradiction_stats",
]
