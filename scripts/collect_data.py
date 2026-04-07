#!/usr/bin/env python
"""
Incremental data collection script for EpistemicGate experiments.

This script manages multi-session data collection:
  - Tracks progress across sessions
  - Respects per-session limits
  - Handles graceful interruption
  - Provides collection statistics

Usage:
    # Run baseline collection (no EpistemicGate)
    python scripts/collect_data.py --baseline --max 50
    
    # Check collection progress
    python scripts/collect_data.py --status
    
    # Resume collection
    python scripts/collect_data.py --resume --max 50
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def show_status():
    """Display current collection status."""
    from pipeline.logger import RunLogger
    
    logger = RunLogger()
    stats = logger.get_collection_stats()
    
    print("\n" + "=" * 60)
    print("Collection Status")
    print("=" * 60)
    
    print(f"\nTotal runs:          {stats['total_runs']}")
    print(f"  Baseline runs:     {stats['baseline_runs']}")
    print(f"  Gate runs:         {stats['gate_runs']}")
    print(f"  Successful runs:   {stats['successful_runs']}")
    print(f"  Success rate:      {stats['success_rate']:.1%}")
    
    print(f"\nContradictions:      {stats['total_contradictions']}")
    print(f"  Avg per run:       {stats['avg_contradictions_per_run']:.1f}")
    
    print("\nBy domain:")
    for domain, domain_stats in stats.get('by_domain', {}).items():
        print(f"  {domain}: {domain_stats['count']} runs "
              f"({domain_stats['successes']}/{domain_stats['count']} success)")
    
    # Show remaining work
    from pipeline.tasks import get_task_id_list
    from pipeline.agents import get_valid_agent_counts
    
    remaining = logger.get_remaining_combinations(
        get_task_id_list(),
        get_valid_agent_counts(),
        include_gate=True,
    )
    
    print(f"\nRemaining combinations: {len(remaining)}")
    print("=" * 60)


def run_collection(args):
    """Run data collection."""
    from pipeline.runner import PipelineRunner, BatchCollector
    from pipeline.tasks import get_task_id_list
    from pipeline.agents import get_valid_agent_counts
    
    print("\n" + "=" * 60)
    print("EpistemicGate Data Collection")
    print("=" * 60)
    
    # Determine what to collect
    agent_counts = [3, 5, 7] if not args.agents else [int(x) for x in args.agents.split(",")]
    
    if args.domain:
        from pipeline.tasks import get_tasks_for_domain
        task_ids = [t["id"] for t in get_tasks_for_domain(args.domain)]
    else:
        task_ids = get_task_id_list()
    
    include_gate = not args.baseline
    
    print(f"\nConfiguration:")
    print(f"  Tasks: {len(task_ids)} tasks")
    print(f"  Agent counts: {agent_counts}")
    print(f"  Include gate runs: {include_gate}")
    print(f"  Max per session: {args.max}")
    
    # Create collector
    runner = PipelineRunner(log_to_console=True)
    collector = BatchCollector(
        runner=runner,
        max_per_session=args.max,
        checkpoint_interval=args.checkpoint,
    )
    
    # Run collection
    print("\n" + "-" * 60)
    results = collector.collect(
        task_ids=task_ids,
        agent_counts=agent_counts,
        include_gate=include_gate,
        session_notes=args.notes,
    )
    
    # Summary
    print("\n" + "=" * 60)
    print("Collection Complete")
    print("=" * 60)
    print(f"  Runs completed: {results['runs_completed']}")
    print(f"  Runs failed:    {results['runs_failed']}")
    print(f"  Remaining:      {results['remaining']}")
    print(f"  Session ID:     {results['session_id'][:8]}...")
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="EpistemicGate data collection script",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Check current progress
  python collect_data.py --status
  
  # Collect 50 baseline runs
  python collect_data.py --baseline --max 50
  
  # Collect runs including EpistemicGate
  python collect_data.py --max 50
  
  # Collect only 3-agent runs
  python collect_data.py --agents 3 --max 50
  
  # Collect only software_engineering tasks
  python collect_data.py --domain software_engineering --max 30
        """
    )
    
    parser.add_argument(
        "--status",
        action="store_true",
        help="Show collection status and exit"
    )
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Collect baseline runs only (no EpistemicGate)"
    )
    parser.add_argument(
        "--max",
        type=int,
        default=50,
        help="Maximum runs per session (default: 50)"
    )
    parser.add_argument(
        "--checkpoint",
        type=int,
        default=10,
        help="Checkpoint interval (default: 10)"
    )
    parser.add_argument(
        "--agents",
        type=str,
        help="Agent counts to run, comma-separated (e.g., '3,5')"
    )
    parser.add_argument(
        "--domain",
        type=str,
        choices=["software_engineering", "research", "data_analysis"],
        help="Only collect tasks from this domain"
    )
    parser.add_argument(
        "--notes",
        type=str,
        default=None,
        help="Notes for this collection session"
    )
    
    args = parser.parse_args()
    
    if args.status:
        show_status()
        return 0
    
    run_collection(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
