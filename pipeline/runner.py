"""
Core pipeline runner for EpistemicGate experiments.

This is the central execution engine. It:
  1. Executes agents in sequence with automatic key rotation
  2. Extracts beliefs from each agent response
  3. Optionally runs EpistemicGate checks between agents
  4. Evaluates final output for success/failure
  5. Logs complete run data to SQLite

Usage:
    runner = PipelineRunner()
    run = runner.run(task, agent_config)
    print(run.to_log_line())
"""

from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Optional

from config.settings import settings

if TYPE_CHECKING:
    from schemas.run import PipelineRun

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# Key Rotator
# ══════════════════════════════════════════════════════════════════════════════

class KeyRotator:
    """
    Manages Ollama API key rotation with automatic failover on rate limits.
    
    Thread-safe for single-threaded use (no concurrent access assumed).
    Implements the SupportsCallWithRetry protocol used by extraction and evaluation.
    """

    def __init__(self, keys: Optional[list[str]] = None, host: Optional[str] = None):
        """
        Initialize the rotator.
        
        Args:
            keys: List of API keys. If None, uses settings.OLLAMA_KEYS.
            host: Ollama host URL. If None, uses settings.OLLAMA_HOST.
        """
        self.keys = keys if keys is not None else settings.OLLAMA_KEYS
        self.host = host if host is not None else settings.OLLAMA_HOST
        
        if not self.keys:
            raise RuntimeError(
                "No API keys configured. Set OLLAMA_KEY_1 in your .env file."
            )
        
        self.current_index = 0
        self.exhausted: set[int] = set()
        self.rotations = 0
        self._client = None

    @property
    def current_key(self) -> str:
        """Return the currently active key."""
        return self.keys[self.current_index]

    @property
    def key_number(self) -> int:
        """Return 1-indexed key number for logging."""
        return self.current_index + 1

    def _get_client(self):
        """Get or create an Ollama client for the current key."""
        try:
            from ollama import Client
        except ImportError:
            raise ImportError(
                "ollama package not installed. Run: pip install ollama"
            )
        
        return Client(
            host=self.host,
            headers={"Authorization": f"Bearer {self.current_key}"}
        )

    def rotate(self) -> bool:
        """
        Rotate to the next available key.
        
        Returns:
            True if rotation succeeded, False if all keys exhausted.
        """
        self.exhausted.add(self.current_index)
        
        for i in range(len(self.keys)):
            candidate = (self.current_index + i + 1) % len(self.keys)
            if candidate not in self.exhausted:
                self.current_index = candidate
                self.rotations += 1
                self._client = None  # Force new client creation
                logger.info("Rotated to key #%d", self.key_number)
                return True
        
        return False

    def reset(self) -> None:
        """Reset exhausted keys (call between runs if needed)."""
        self.exhausted.clear()
        self._client = None

    def call_with_retry(
        self,
        model: str,
        messages: list[dict],
        max_attempts: Optional[int] = None,
    ) -> str:
        """
        Make an LLM call with automatic key rotation on rate limit.
        
        Args:
            model: Ollama model name
            messages: Chat messages list
            max_attempts: Max retry attempts (defaults to number of keys + 1)
            
        Returns:
            Response content string
            
        Raises:
            RuntimeError: If all keys are exhausted or non-rate-limit error occurs
        """
        if max_attempts is None:
            max_attempts = len(self.keys) + 1

        last_error = None
        
        for attempt in range(max_attempts):
            try:
                client = self._get_client()
                response = client.chat(model=model, messages=messages)
                return response["message"]["content"]
            
            except Exception as e:
                last_error = e
                err_str = str(e).lower()
                
                # Check if it's a rate limit error
                is_rate_limit = any(
                    indicator in err_str
                    for indicator in ["rate", "429", "limit", "quota", "too many"]
                )
                
                if is_rate_limit:
                    logger.warning("Rate limit hit on key #%d: %s", self.key_number, e)
                    if not self.rotate():
                        raise RuntimeError(
                            f"All API keys exhausted. Last error: {e}"
                        ) from e
                else:
                    # Non-rate-limit error — don't retry with different key
                    raise

        raise RuntimeError(
            f"All retry attempts failed. Last error: {last_error}"
        ) from last_error


# ══════════════════════════════════════════════════════════════════════════════
# Pipeline Runner
# ══════════════════════════════════════════════════════════════════════════════

class PipelineRunner:
    """
    Executes multi-agent pipeline runs with belief extraction and logging.
    
    Args:
        epistemicgate: Optional EpistemicGate instance for intervention mode.
                       If None, runs in baseline/observation mode.
        auto_save: If True, automatically save runs to database.
        log_to_console: If True, print progress to console.
    """

    def __init__(
        self,
        epistemicgate=None,
        auto_save: bool = True,
        log_to_console: bool = True,
    ):
        self.rotator = KeyRotator()
        self.gate = epistemicgate
        self.auto_save = auto_save
        self.log_to_console = log_to_console
        
        # Lazy-loaded components
        self._extractor = None
        self._evaluator = None
        self._logger = None
        self._diff = None

    @property
    def extractor(self):
        """Lazy-load belief extractor."""
        if self._extractor is None:
            from extraction.extractor import BeliefExtractor
            self._extractor = BeliefExtractor(self.rotator)
        return self._extractor

    @property
    def evaluator(self):
        """Lazy-load pipeline evaluator."""
        if self._evaluator is None:
            from pipeline.evaluator import PipelineEvaluator
            self._evaluator = PipelineEvaluator(self.rotator)
        return self._evaluator

    @property
    def db_logger(self):
        """Lazy-load database logger."""
        if self._logger is None:
            from pipeline.logger import RunLogger
            self._logger = RunLogger()
        return self._logger

    def run(
        self,
        task: dict,
        agent_config: list[dict],
        run_id: Optional[str] = None,
    ) -> "PipelineRun":
        """
        Execute a complete pipeline run.
        
        Args:
            task: Task definition dict with id, domain, initial_prompt, etc.
            agent_config: List of agent definition dicts
            run_id: Optional run ID (generated if not provided)
            
        Returns:
            Completed PipelineRun object
        """
        from schemas.run import PipelineRun, AgentStep
        
        run_id = run_id or str(uuid.uuid4())
        start_time = time.time()
        steps: list[AgentStep] = []
        errors: list[str] = []
        context: dict[str, str] = {"initial_task": task["initial_prompt"]}
        
        if self.log_to_console:
            gate_mode = "GATE" if self.gate else "BASE"
            print(f"\n[{gate_mode}] Starting run {run_id[:8]}... | "
                  f"task={task['id']} agents={len(agent_config)}")

        # Reset rotator exhaustion between runs
        self.rotator.reset()

        # Execute each agent
        for i, agent_def in enumerate(agent_config):
            step_num = i + 1
            step_start = time.time()
            agent_name = agent_def["name"]
            
            if self.log_to_console:
                print(f"  Step {step_num}/{len(agent_config)}: {agent_name}...", end=" ", flush=True)

            # Build prompt from context
            prompt = self._build_prompt(agent_def, context, task)

            # EpistemicGate pre-delivery check (if active and not first agent)
            if self.gate and i > 0 and steps:
                prompt = self.gate.pre_delivery_check(
                    run_id=run_id,
                    sender_step=steps[-1],
                    receiver_agent=agent_name,
                    message=prompt,
                    step_position=i,
                )

            # Execute agent
            try:
                response = self.rotator.call_with_retry(
                    model=settings.OLLAMA_MODEL,
                    messages=[
                        {"role": "system", "content": agent_def["system_prompt"]},
                        {"role": "user", "content": prompt},
                    ],
                )
            except Exception as e:
                error_msg = f"Agent {agent_name} failed: {str(e)[:200]}"
                errors.append(error_msg)
                logger.error(error_msg)
                if self.log_to_console:
                    print(f"FAILED ({e})")
                break

            # Extract belief from response
            belief = self.extractor.extract(
                run_id=run_id,
                agent_name=agent_name,
                step=step_num,
                message=response,
            )

            latency_ms = int((time.time() - step_start) * 1000)

            step = AgentStep(
                agent_name=agent_name,
                step=step_num,
                prompt=prompt[:500],
                response=response,
                response_truncated=response[:500],
                belief=belief,
                latency_ms=latency_ms,
                key_used=self.rotator.key_number,
            )
            steps.append(step)

            if self.log_to_console:
                belief_ok = "✓" if belief.extraction_success else "✗"
                print(f"done ({latency_ms}ms, belief:{belief_ok})")

            # Update context for next agent
            context[agent_def["produces"]] = response
            if agent_def.get("receives") == "all_previous":
                context["all_previous"] = "\n\n".join(
                    f"== {s.agent_name} ==\n{s.response}" for s in steps
                )

        # Evaluate success
        if self.log_to_console:
            print("  Evaluating...", end=" ", flush=True)
        
        eval_result = self.evaluator.evaluate(task, steps)
        success, score, reasoning, failure_type = eval_result.to_tuple()
        
        if self.log_to_console:
            result_icon = "✓" if success else "✗"
            print(f"{result_icon} score={score:.2f}")

        # Detect contradictions across all steps
        contradictions = self._detect_contradictions(run_id, steps)

        # Build the final run object
        total_time = round(time.time() - start_time, 2)
        
        pipeline_run = PipelineRun(
            run_id=run_id,
            timestamp=datetime.now(timezone.utc),
            task_domain=task["domain"],
            task_variant=int(task["id"].split("_")[1]),
            agent_count=len(agent_config),
            model=settings.OLLAMA_MODEL,
            epistemicgate_active=self.gate is not None,
            steps=steps,
            contradictions=contradictions,
            interventions=self.gate.get_interventions(run_id) if self.gate else [],
            success=success,
            success_score=score,
            failure_step=None,  # TODO: Could infer from evaluator
            failure_type=failure_type,
            evaluator_reasoning=reasoning,
            total_time_s=total_time,
            key_rotations=self.rotator.rotations,
            errors=errors,
        )

        if self.log_to_console:
            print(pipeline_run.to_log_line())

        # Save to database
        if self.auto_save:
            try:
                self.db_logger.save(pipeline_run)
                self.db_logger.record_progress(
                    task_id=task["id"],
                    agent_count=len(agent_config),
                    gate_active=self.gate is not None,
                    run_id=run_id,
                )
            except Exception as e:
                logger.error("Failed to save run to database: %s", e)
                errors.append(f"Database save failed: {str(e)[:100]}")

        return pipeline_run

    def _build_prompt(
        self,
        agent_def: dict,
        context: dict[str, str],
        task: dict,
    ) -> str:
        """Build the prompt for an agent based on what it receives."""
        receives = agent_def["receives"]
        
        if receives == "initial_task":
            return task["initial_prompt"]
        elif receives == "all_previous":
            return context.get("all_previous", "[No previous outputs available]")
        else:
            return context.get(receives, f"[No {receives} available]")

    def _detect_contradictions(self, run_id: str, steps: list) -> list:
        """Detect contradictions between consecutive agent beliefs."""
        # Import here to avoid circular dependency
        # Note: BeliefDiff will be built in Phase 3 (epistemicgate/diff.py)
        # For now, return empty list — contradictions will be detected later
        
        try:
            from epistemicgate.diff import BeliefDiff
            if self._diff is None:
                self._diff = BeliefDiff()
            return self._diff.diff_all_steps(run_id, steps)
        except ImportError:
            # BeliefDiff not yet built — return empty list
            # This allows Phase 1 data collection to proceed
            logger.debug("BeliefDiff not available, skipping contradiction detection")
            return []


# ══════════════════════════════════════════════════════════════════════════════
# Batch Collection
# ══════════════════════════════════════════════════════════════════════════════

class BatchCollector:
    """
    Manages incremental data collection across multiple sessions.
    
    Handles:
      - Resuming from previous sessions
      - Respecting per-session limits
      - Checkpointing progress
      - Graceful interruption
    """

    def __init__(
        self,
        runner: Optional[PipelineRunner] = None,
        max_per_session: Optional[int] = None,
        checkpoint_interval: int = 10,
    ):
        """
        Initialize batch collector.
        
        Args:
            runner: PipelineRunner instance (created if None)
            max_per_session: Max runs per session (from settings if None)
            checkpoint_interval: Save progress every N runs
        """
        self.runner = runner or PipelineRunner()
        self.max_per_session = max_per_session or int(
            settings.SLEEP_BETWEEN_RUNS if hasattr(settings, 'MAX_RUNS_PER_SESSION') 
            else 50
        )
        self.checkpoint_interval = checkpoint_interval
        self._interrupted = False

    def collect(
        self,
        task_ids: Optional[list[str]] = None,
        agent_counts: Optional[list[int]] = None,
        include_gate: bool = False,
        session_notes: Optional[str] = None,
    ) -> dict:
        """
        Run batch data collection with automatic resume.
        
        Args:
            task_ids: List of task IDs to run (all if None)
            agent_counts: List of agent counts to run (all if None)
            include_gate: If True, run both baseline and gate versions
            session_notes: Notes for this collection session
            
        Returns:
            Dict with collection statistics
        """
        from pipeline.tasks import get_task, get_task_id_list
        from pipeline.agents import get_agent_config, get_valid_agent_counts
        
        # Defaults
        task_ids = task_ids or get_task_id_list()
        agent_counts = agent_counts or get_valid_agent_counts()
        
        # Get remaining work
        remaining = self.runner.db_logger.get_remaining_combinations(
            task_ids, agent_counts, include_gate
        )
        
        if not remaining:
            print("All combinations already completed!")
            return {"runs_completed": 0, "runs_failed": 0, "message": "Nothing to do"}

        print(f"Found {len(remaining)} remaining combinations")
        print(f"Max per session: {self.max_per_session}")
        
        # Start session
        session_id = str(uuid.uuid4())
        self.runner.db_logger.start_collection_session(session_id, session_notes)
        
        runs_completed = 0
        runs_failed = 0
        
        try:
            for i, (task_id, agent_count, gate_active) in enumerate(remaining):
                if self._interrupted:
                    print("\nInterrupted by user")
                    break
                
                if runs_completed >= self.max_per_session:
                    print(f"\nReached session limit ({self.max_per_session})")
                    break
                
                # Run the pipeline
                task = get_task(task_id)
                config = get_agent_config(agent_count)
                
                # Set up gate if needed
                if gate_active:
                    from epistemicgate.gate import EpistemicGate
                    self.runner.gate = EpistemicGate(threshold=settings.LETHALITY_THRESHOLD)
                else:
                    self.runner.gate = None
                
                try:
                    self.runner.run(task, config)
                    runs_completed += 1
                except Exception as e:
                    logger.error("Run failed: %s", e)
                    runs_failed += 1
                
                # Sleep between runs
                if i < len(remaining) - 1:
                    time.sleep(settings.SLEEP_BETWEEN_RUNS)
                
                # Checkpoint
                if (runs_completed + runs_failed) % self.checkpoint_interval == 0:
                    stats = self.runner.db_logger.get_collection_stats()
                    print(f"\n--- Checkpoint: {stats['total_runs']} total runs ---\n")

        except KeyboardInterrupt:
            self._interrupted = True
            print("\nReceived interrupt signal")
        
        finally:
            # End session
            self.runner.db_logger.end_collection_session(
                session_id, runs_completed, runs_failed
            )

        return {
            "session_id": session_id,
            "runs_completed": runs_completed,
            "runs_failed": runs_failed,
            "remaining": len(remaining) - runs_completed - runs_failed,
        }

    def interrupt(self) -> None:
        """Signal the collector to stop after current run."""
        self._interrupted = True
