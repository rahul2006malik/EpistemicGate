"""
SQLite persistence layer for EpistemicGate pipeline runs.

Key features:
  1. Atomic writes — runs saved only after full completion
  2. Transaction wrapping — all inserts in single transaction
  3. Progress tracking — resume multi-session data collection
  4. Schema validation — Pydantic validation before save
  5. Query helpers — retrieve runs, contradictions, beliefs

Tables:
  - runs:                 Pipeline run metadata
  - agent_steps:          Individual agent execution records
  - beliefs:              Extracted belief snapshots
  - contradictions:       Detected contradictions
  - interventions:        EpistemicGate interventions
  - collection_progress:  Tracks completed task/config combinations
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from schemas.run import PipelineRun

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# SQL Schema
# ══════════════════════════════════════════════════════════════════════════════

CREATE_TABLES_SQL = """
-- Main runs table
CREATE TABLE IF NOT EXISTS runs (
    run_id              TEXT PRIMARY KEY,
    timestamp           TEXT NOT NULL,
    task_domain         TEXT NOT NULL,
    task_variant        INTEGER NOT NULL,
    task_id             TEXT NOT NULL,
    agent_count         INTEGER NOT NULL,
    model               TEXT NOT NULL,
    gate_active         INTEGER NOT NULL DEFAULT 0,
    success             INTEGER NOT NULL,
    success_score       REAL NOT NULL,
    failure_step        INTEGER,
    failure_type        TEXT,
    evaluator_reason    TEXT NOT NULL,
    total_time_s        REAL NOT NULL,
    key_rotations       INTEGER NOT NULL DEFAULT 0,
    errors              TEXT NOT NULL DEFAULT '[]',
    created_at          TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Agent execution steps
CREATE TABLE IF NOT EXISTS agent_steps (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id              TEXT NOT NULL,
    agent_name          TEXT NOT NULL,
    step                INTEGER NOT NULL,
    prompt              TEXT NOT NULL,
    response            TEXT NOT NULL,
    response_truncated  TEXT NOT NULL,
    latency_ms          INTEGER NOT NULL,
    key_used            INTEGER NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE,
    UNIQUE (run_id, step)
);

-- Extracted beliefs
CREATE TABLE IF NOT EXISTS beliefs (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id                  TEXT NOT NULL,
    agent_name              TEXT NOT NULL,
    step                    INTEGER NOT NULL,
    timestamp               TEXT NOT NULL,
    task_understanding      TEXT NOT NULL,
    format_assumption       TEXT NOT NULL,
    dependency_assumption   TEXT NOT NULL,
    state_assumption        TEXT NOT NULL,
    source_message_truncated TEXT NOT NULL,
    extraction_model        TEXT NOT NULL,
    extraction_success      INTEGER NOT NULL,
    extraction_error        TEXT,
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE,
    UNIQUE (run_id, step)
);

-- Detected contradictions
CREATE TABLE IF NOT EXISTS contradictions (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    contradiction_id        TEXT UNIQUE NOT NULL,
    run_id                  TEXT NOT NULL,
    timestamp               TEXT NOT NULL,
    sender_agent            TEXT NOT NULL,
    receiver_agent          TEXT NOT NULL,
    step_position           INTEGER NOT NULL,
    total_steps             INTEGER NOT NULL,
    field                   TEXT NOT NULL,
    sender_belief           TEXT NOT NULL,
    receiver_belief         TEXT NOT NULL,
    lexical_overlap         REAL NOT NULL,
    semantic_similarity     REAL NOT NULL,
    combined_score          REAL NOT NULL,
    severity                TEXT NOT NULL,
    lethality_score         REAL,
    lethality_label         TEXT,
    correlated_with_failure INTEGER,
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
);

-- Interventions applied
CREATE TABLE IF NOT EXISTS interventions (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    intervention_id         TEXT UNIQUE NOT NULL,
    run_id                  TEXT NOT NULL,
    contradiction_id        TEXT NOT NULL,
    timestamp               TEXT NOT NULL,
    mode                    TEXT NOT NULL,
    injected_message        TEXT NOT NULL,
    target_agent            TEXT NOT NULL,
    resolved                INTEGER,
    post_overlap_score      REAL,
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
);

-- Collection progress tracking for incremental runs
CREATE TABLE IF NOT EXISTS collection_progress (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id             TEXT NOT NULL,
    agent_count         INTEGER NOT NULL,
    gate_active         INTEGER NOT NULL,
    run_id              TEXT NOT NULL,
    completed_at        TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (task_id, agent_count, gate_active, run_id)
);

-- Collection sessions for tracking multi-day collection
CREATE TABLE IF NOT EXISTS collection_sessions (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id          TEXT UNIQUE NOT NULL,
    started_at          TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    ended_at            TEXT,
    runs_completed      INTEGER NOT NULL DEFAULT 0,
    runs_failed         INTEGER NOT NULL DEFAULT 0,
    notes               TEXT
);

-- Indexes for common queries
CREATE INDEX IF NOT EXISTS idx_runs_domain ON runs(task_domain);
CREATE INDEX IF NOT EXISTS idx_runs_success ON runs(success);
CREATE INDEX IF NOT EXISTS idx_runs_gate ON runs(gate_active);
CREATE INDEX IF NOT EXISTS idx_contradictions_run ON contradictions(run_id);
CREATE INDEX IF NOT EXISTS idx_beliefs_run ON beliefs(run_id);
CREATE INDEX IF NOT EXISTS idx_progress_task ON collection_progress(task_id, agent_count);
"""


# ══════════════════════════════════════════════════════════════════════════════
# Database Manager
# ══════════════════════════════════════════════════════════════════════════════

class RunLogger:
    """
    Handles all database operations for pipeline runs.
    
    Thread-safe through connection-per-operation pattern.
    Supports incremental data collection across multiple sessions.
    """

    def __init__(self, db_path: Optional[str] = None):
        """
        Initialize the logger.
        
        Args:
            db_path: Path to SQLite database. If None, uses settings.DATABASE_URL.
        """
        if db_path is None:
            from config.settings import settings
            db_url = settings.DATABASE_URL
            # Handle sqlite:/// prefix
            if db_url.startswith("sqlite:///"):
                db_path = db_url[10:]
            else:
                db_path = db_url
        
        self.db_path = db_path
        self._ensure_db_dir()
        self._init_schema()

    def _ensure_db_dir(self) -> None:
        """Create database directory if it doesn't exist."""
        db_dir = os.path.dirname(self.db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)

    @contextmanager
    def _get_connection(self):
        """Context manager for database connections."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        """Initialize database schema."""
        with self._get_connection() as conn:
            conn.executescript(CREATE_TABLES_SQL)
            conn.commit()

    # ══════════════════════════════════════════════════════════════════════════
    # Save Operations
    # ══════════════════════════════════════════════════════════════════════════

    def save(self, run: "PipelineRun") -> None:
        """
        Save a complete PipelineRun to the database.
        
        This is an atomic operation — either all data is saved or none.
        
        Args:
            run: A validated PipelineRun object
            
        Raises:
            sqlite3.IntegrityError: If run_id already exists
            ValueError: If run fails validation
        """
        # Validate the run object
        run_dict = run.model_dump()
        
        with self._get_connection() as conn:
            try:
                # Insert run
                conn.execute("""
                    INSERT INTO runs (
                        run_id, timestamp, task_domain, task_variant, task_id,
                        agent_count, model, gate_active, success, success_score,
                        failure_step, failure_type, evaluator_reason,
                        total_time_s, key_rotations, errors
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    run.run_id,
                    run.timestamp.isoformat(),
                    run.task_domain,
                    run.task_variant,
                    f"{run.task_domain[:2]}_{run.task_variant:03d}",
                    run.agent_count,
                    run.model,
                    1 if run.epistemicgate_active else 0,
                    1 if run.success else 0,
                    run.success_score,
                    run.failure_step,
                    run.failure_type,
                    run.evaluator_reasoning,
                    run.total_time_s,
                    run.key_rotations,
                    json.dumps(run.errors),
                ))

                # Insert agent steps
                for step in run.steps:
                    conn.execute("""
                        INSERT INTO agent_steps (
                            run_id, agent_name, step, prompt, response,
                            response_truncated, latency_ms, key_used
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        run.run_id,
                        step.agent_name,
                        step.step,
                        step.prompt,
                        step.response,
                        step.response_truncated,
                        step.latency_ms,
                        step.key_used,
                    ))

                    # Insert belief if present
                    if step.belief is not None:
                        b = step.belief
                        conn.execute("""
                            INSERT INTO beliefs (
                                run_id, agent_name, step, timestamp,
                                task_understanding, format_assumption,
                                dependency_assumption, state_assumption,
                                source_message_truncated, extraction_model,
                                extraction_success, extraction_error
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """, (
                            b.run_id,
                            b.agent_name,
                            b.step,
                            b.timestamp.isoformat(),
                            b.task_understanding,
                            b.format_assumption,
                            b.dependency_assumption,
                            b.state_assumption,
                            b.source_message_truncated,
                            b.extraction_model,
                            1 if b.extraction_success else 0,
                            b.extraction_error,
                        ))

                # Insert contradictions
                for c in run.contradictions:
                    conn.execute("""
                        INSERT INTO contradictions (
                            contradiction_id, run_id, timestamp,
                            sender_agent, receiver_agent, step_position, total_steps,
                            field, sender_belief, receiver_belief,
                            lexical_overlap, semantic_similarity, combined_score,
                            severity, lethality_score, lethality_label,
                            correlated_with_failure
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        c.contradiction_id,
                        c.run_id,
                        c.timestamp.isoformat(),
                        c.sender_agent,
                        c.receiver_agent,
                        c.step_position,
                        c.total_steps,
                        c.field.value,
                        c.sender_belief,
                        c.receiver_belief,
                        c.lexical_overlap,
                        c.semantic_similarity,
                        c.combined_score,
                        c.severity.value,
                        c.lethality_score,
                        c.lethality_label.value if c.lethality_label else None,
                        1 if c.correlated_with_failure else (0 if c.correlated_with_failure is False else None),
                    ))

                # Insert interventions
                for iv in run.interventions:
                    conn.execute("""
                        INSERT INTO interventions (
                            intervention_id, run_id, contradiction_id, timestamp,
                            mode, injected_message, target_agent,
                            resolved, post_overlap_score
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        iv.intervention_id,
                        iv.run_id,
                        iv.contradiction_id,
                        iv.timestamp.isoformat(),
                        iv.mode.value,
                        iv.injected_message,
                        iv.target_agent,
                        1 if iv.resolved else (0 if iv.resolved is False else None),
                        iv.post_overlap_score,
                    ))

                conn.commit()
                logger.info("Saved run %s (success=%s, contradictions=%d)",
                            run.run_id, run.success, len(run.contradictions))

            except Exception as e:
                conn.rollback()
                logger.error("Failed to save run %s: %s", run.run_id, e)
                raise

    # ══════════════════════════════════════════════════════════════════════════
    # Progress Tracking (for incremental collection)
    # ══════════════════════════════════════════════════════════════════════════

    def record_progress(
        self,
        task_id: str,
        agent_count: int,
        gate_active: bool,
        run_id: str,
    ) -> None:
        """Record that a specific task/config combination has been completed."""
        with self._get_connection() as conn:
            conn.execute("""
                INSERT OR IGNORE INTO collection_progress 
                (task_id, agent_count, gate_active, run_id)
                VALUES (?, ?, ?, ?)
            """, (task_id, agent_count, 1 if gate_active else 0, run_id))
            conn.commit()

    def get_completed_combinations(self) -> set[tuple[str, int, bool]]:
        """
        Get all completed task/config combinations.
        
        Returns:
            Set of (task_id, agent_count, gate_active) tuples
        """
        with self._get_connection() as conn:
            rows = conn.execute("""
                SELECT DISTINCT task_id, agent_count, gate_active
                FROM collection_progress
            """).fetchall()
            return {
                (row["task_id"], row["agent_count"], bool(row["gate_active"]))
                for row in rows
            }

    def get_remaining_combinations(
        self,
        all_task_ids: list[str],
        agent_counts: list[int],
        include_gate: bool = True,
    ) -> list[tuple[str, int, bool]]:
        """
        Get task/config combinations that haven't been run yet.
        
        Args:
            all_task_ids: List of all task IDs
            agent_counts: List of agent counts to include (e.g., [3, 5, 7])
            include_gate: If True, include both gate_active=True and False
            
        Returns:
            List of (task_id, agent_count, gate_active) tuples not yet completed
        """
        completed = self.get_completed_combinations()
        
        all_combinations = []
        gate_values = [False, True] if include_gate else [False]
        
        for task_id in all_task_ids:
            for agent_count in agent_counts:
                for gate_active in gate_values:
                    combo = (task_id, agent_count, gate_active)
                    if combo not in completed:
                        all_combinations.append(combo)
        
        return all_combinations

    def get_collection_stats(self) -> dict:
        """Get statistics about data collection progress."""
        with self._get_connection() as conn:
            total_runs = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
            baseline_runs = conn.execute(
                "SELECT COUNT(*) FROM runs WHERE gate_active = 0"
            ).fetchone()[0]
            gate_runs = conn.execute(
                "SELECT COUNT(*) FROM runs WHERE gate_active = 1"
            ).fetchone()[0]
            successful_runs = conn.execute(
                "SELECT COUNT(*) FROM runs WHERE success = 1"
            ).fetchone()[0]
            total_contradictions = conn.execute(
                "SELECT COUNT(*) FROM contradictions"
            ).fetchone()[0]
            
            # Progress by domain
            domain_stats = {}
            for row in conn.execute("""
                SELECT task_domain, COUNT(*) as count, 
                       SUM(success) as successes
                FROM runs GROUP BY task_domain
            """).fetchall():
                domain_stats[row["task_domain"]] = {
                    "count": row["count"],
                    "successes": row["successes"],
                }

            return {
                "total_runs": total_runs,
                "baseline_runs": baseline_runs,
                "gate_runs": gate_runs,
                "successful_runs": successful_runs,
                "success_rate": successful_runs / total_runs if total_runs > 0 else 0,
                "total_contradictions": total_contradictions,
                "avg_contradictions_per_run": total_contradictions / total_runs if total_runs > 0 else 0,
                "by_domain": domain_stats,
            }

    # ══════════════════════════════════════════════════════════════════════════
    # Session Management
    # ══════════════════════════════════════════════════════════════════════════

    def start_collection_session(self, session_id: str, notes: Optional[str] = None) -> None:
        """Record the start of a collection session."""
        with self._get_connection() as conn:
            conn.execute("""
                INSERT INTO collection_sessions (session_id, notes)
                VALUES (?, ?)
            """, (session_id, notes))
            conn.commit()

    def end_collection_session(
        self,
        session_id: str,
        runs_completed: int,
        runs_failed: int,
    ) -> None:
        """Record the end of a collection session."""
        with self._get_connection() as conn:
            conn.execute("""
                UPDATE collection_sessions
                SET ended_at = CURRENT_TIMESTAMP,
                    runs_completed = ?,
                    runs_failed = ?
                WHERE session_id = ?
            """, (runs_completed, runs_failed, session_id))
            conn.commit()

    # ══════════════════════════════════════════════════════════════════════════
    # Query Operations
    # ══════════════════════════════════════════════════════════════════════════

    def get_run(self, run_id: str) -> Optional[dict]:
        """Retrieve a single run by ID."""
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            return dict(row) if row else None

    def get_runs(
        self,
        limit: int = 100,
        offset: int = 0,
        domain: Optional[str] = None,
        gate_active: Optional[bool] = None,
        success: Optional[bool] = None,
    ) -> list[dict]:
        """
        Retrieve runs with optional filtering.
        
        Args:
            limit: Maximum number of runs to return
            offset: Number of runs to skip
            domain: Filter by task domain
            gate_active: Filter by EpistemicGate active status
            success: Filter by success status
            
        Returns:
            List of run dicts
        """
        query = "SELECT * FROM runs WHERE 1=1"
        params = []
        
        if domain is not None:
            query += " AND task_domain = ?"
            params.append(domain)
        if gate_active is not None:
            query += " AND gate_active = ?"
            params.append(1 if gate_active else 0)
        if success is not None:
            query += " AND success = ?"
            params.append(1 if success else 0)
        
        query += " ORDER BY timestamp DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        
        with self._get_connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(row) for row in rows]

    def get_contradictions_for_run(self, run_id: str) -> list[dict]:
        """Get all contradictions for a specific run."""
        with self._get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM contradictions WHERE run_id = ? ORDER BY step_position",
                (run_id,)
            ).fetchall()
            return [dict(row) for row in rows]

    def get_beliefs_for_run(self, run_id: str) -> list[dict]:
        """Get all beliefs for a specific run."""
        with self._get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM beliefs WHERE run_id = ? ORDER BY step",
                (run_id,)
            ).fetchall()
            return [dict(row) for row in rows]

    def run_exists(self, run_id: str) -> bool:
        """Check if a run ID already exists."""
        with self._get_connection() as conn:
            count = conn.execute(
                "SELECT COUNT(*) FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()[0]
            return count > 0

    def delete_run(self, run_id: str) -> bool:
        """
        Delete a run and all associated data.
        
        Args:
            run_id: The run to delete
            
        Returns:
            True if a run was deleted, False if run_id not found
        """
        with self._get_connection() as conn:
            cursor = conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
            conn.commit()
            return cursor.rowcount > 0
