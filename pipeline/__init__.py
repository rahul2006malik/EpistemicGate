"""
EpistemicGate Pipeline Module

This module provides:
  - Task definitions (30 tasks across 3 domains)
  - Agent configurations (3/5/7 agent pipelines)
  - Pipeline execution with belief extraction
  - Automated success/failure evaluation
  - SQLite persistence with incremental collection support
"""

from .tasks import (
    ALL_TASKS,
    SOFTWARE_ENGINEERING_TASKS,
    RESEARCH_TASKS,
    DATA_ANALYSIS_TASKS,
    TASKS_BY_ID,
    TASKS_BY_DOMAIN,
    get_task,
    get_tasks_for_domain,
    get_task_id_list,
)

from .agents import (
    AGENT_CONFIGS,
    get_agent_config,
    get_agent_names,
    get_valid_agent_counts,
)

from .runner import (
    KeyRotator,
    PipelineRunner,
    BatchCollector,
)

from .evaluator import (
    PipelineEvaluator,
    EvaluationResult,
    evaluate_run,
)

from .logger import RunLogger

__all__ = [
    # Tasks
    "ALL_TASKS",
    "SOFTWARE_ENGINEERING_TASKS",
    "RESEARCH_TASKS",
    "DATA_ANALYSIS_TASKS",
    "TASKS_BY_ID",
    "TASKS_BY_DOMAIN",
    "get_task",
    "get_tasks_for_domain",
    "get_task_id_list",
    # Agents
    "AGENT_CONFIGS",
    "get_agent_config",
    "get_agent_names",
    "get_valid_agent_counts",
    # Runner
    "KeyRotator",
    "PipelineRunner",
    "BatchCollector",
    # Evaluator
    "PipelineEvaluator",
    "EvaluationResult",
    "evaluate_run",
    # Logger
    "RunLogger",
]
