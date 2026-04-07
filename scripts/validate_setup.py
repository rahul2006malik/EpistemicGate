#!/usr/bin/env python
"""
Quick validation script for the pipeline module.

Run this after setting up your .env file to verify:
  1. Imports work correctly
  2. Settings load properly
  3. Database initializes
  4. Task/agent definitions are valid

Usage:
    python scripts/validate_setup.py
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def validate_imports():
    """Check all imports work."""
    print("Checking imports...")
    
    try:
        from config.settings import settings
        print("  [OK] config.settings")
    except ImportError as e:
        print(f"  [FAIL] config.settings: {e}")
        return False

    try:
        from schemas import BeliefSnapshot, Contradiction, Intervention, PipelineRun
        print("  [OK] schemas")
    except ImportError as e:
        print(f"  [FAIL] schemas: {e}")
        return False

    try:
        from extraction import BeliefExtractor, validate, ValidationResult
        print("  [OK] extraction")
    except ImportError as e:
        print(f"  [FAIL] extraction: {e}")
        return False

    try:
        from pipeline import (
            ALL_TASKS, AGENT_CONFIGS, 
            PipelineRunner, RunLogger, 
            get_task, get_agent_config
        )
        print("  [OK] pipeline")
    except ImportError as e:
        print(f"  [FAIL] pipeline: {e}")
        return False

    return True


def validate_settings():
    """Check settings are configured."""
    print("\nChecking settings...")
    
    from config.settings import settings
    
    print(f"  OLLAMA_HOST: {settings.OLLAMA_HOST}")
    print(f"  OLLAMA_MODEL: {settings.OLLAMA_MODEL}")
    print(f"  DATABASE_URL: {settings.DATABASE_URL}")
    print(f"  API Keys configured: {settings.key_count}")
    
    if not settings.has_api_keys:
        print("  [WARN] No API keys configured! Set OLLAMA_KEY_1 in .env")
        return False
    
    print("  [OK] Settings loaded")
    return True


def validate_tasks():
    """Check task definitions."""
    print("\nValidating tasks...")
    
    from pipeline.tasks import ALL_TASKS, TASKS_BY_DOMAIN
    
    print(f"  Total tasks: {len(ALL_TASKS)}")
    
    for domain, tasks in TASKS_BY_DOMAIN.items():
        print(f"    {domain}: {len(tasks)} tasks")
    
    # Validate structure
    required_keys = {"id", "domain", "description", "initial_prompt", "success_criteria"}
    for task in ALL_TASKS:
        missing = required_keys - set(task.keys())
        if missing:
            print(f"  [FAIL] Task {task.get('id', '?')} missing keys: {missing}")
            return False
    
    print("  [OK] All tasks valid")
    return True


def validate_agents():
    """Check agent definitions."""
    print("\nValidating agents...")
    
    from pipeline.agents import AGENT_CONFIGS, get_valid_agent_counts
    
    for count in get_valid_agent_counts():
        config = AGENT_CONFIGS[count]
        print(f"  {count}-agent pipeline: {[a['name'] for a in config]}")
        
        # Validate structure
        for agent in config:
            if not all(k in agent for k in ["name", "system_prompt", "receives", "produces"]):
                print(f"  [FAIL] Agent {agent.get('name', '?')} missing required keys")
                return False
    
    print("  [OK] All agents valid")
    return True


def validate_database():
    """Check database initializes."""
    print("\nInitializing database...")
    
    from pipeline.logger import RunLogger
    
    try:
        logger = RunLogger()
        stats = logger.get_collection_stats()
        print(f"  Current stats: {stats['total_runs']} runs, "
              f"{stats['total_contradictions']} contradictions")
        print("  [OK] Database initialized")
        return True
    except Exception as e:
        print(f"  [FAIL] Database error: {e}")
        return False


def main():
    """Run all validations."""
    print("=" * 60)
    print("EpistemicGate Setup Validation")
    print("=" * 60)
    
    results = []
    
    results.append(("Imports", validate_imports()))
    results.append(("Settings", validate_settings()))
    results.append(("Tasks", validate_tasks()))
    results.append(("Agents", validate_agents()))
    results.append(("Database", validate_database()))
    
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    
    all_passed = True
    for name, passed in results:
        status = "[OK]" if passed else "[FAIL]"
        print(f"  {status} {name}")
        if not passed:
            all_passed = False
    
    print()
    if all_passed:
        print("All checks passed! Ready to run pipelines.")
        return 0
    else:
        print("Some checks failed. Fix issues before proceeding.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
