#!/usr/bin/env python3
"""Analyze metrics from agent runs."""

import json
import os
import sys
from pathlib import Path
from datetime import datetime


def find_latest_metrics_file(metrics_dir: str, pattern: str) -> Path:
    """Find the most recent metrics file matching the pattern."""
    metrics_path = Path(metrics_dir)
    if not metrics_path.exists():
        return None

    files = list(metrics_path.glob(pattern))
    if not files:
        return None

    # Sort by modification time, newest first
    files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    return files[0]


def analyze_experiment_metrics(file_path: Path) -> dict:
    """Analyze experiment_metrics JSON file."""
    with open(file_path, 'r') as f:
        data = json.load(f)

    results = {}

    # Extract LLM usage (API calls)
    if 'llm_usage' in data:
        llm = data['llm_usage']
        results['total_api_calls'] = llm.get('num_calls', 0)
        results['total_tokens'] = llm.get('total_tokens', 0)
        results['prompt_tokens'] = llm.get('total_prompt_tokens', 0)
        results['completion_tokens'] = llm.get('total_completion_tokens', 0)
        results['calls_per_module'] = llm.get('calls_per_module', {})

    # Extract timing
    if 'timing' in data:
        timing = data['timing']
        results['avg_decision_time'] = timing.get('avg_decision_time', 0)
        results['total_decision_time'] = timing.get('total_decision_time', 0)

    # Extract game summary
    if 'game_summary' in data:
        summary = data['game_summary']
        results['total_turns'] = summary.get('total_turns', 0)
        results['outcome'] = summary.get('outcome', 'unknown')

    return results


def analyze_game_metrics(file_path: Path) -> dict:
    """Analyze game_metrics JSON file."""
    with open(file_path, 'r') as f:
        data = json.load(f)

    results = {
        'total_turns': data.get('total_turns', 0),
        'avg_turn_duration': data.get('avg_turn_duration_seconds', 0),
        'avg_decision_cycles_per_turn': data.get('avg_decision_cycles_per_turn', 0),
    }

    # Calculate from turns if available
    if 'turns' in data:
        turns = data['turns']
        if turns:
            durations = [t.get('duration_seconds', 0) for t in turns]
            results['turn_durations'] = durations
            results['min_turn_duration'] = min(durations) if durations else 0
            results['max_turn_duration'] = max(durations) if durations else 0

    return results


def analyze_game_data(file_path: Path) -> dict:
    """Analyze game_data JSON file."""
    with open(file_path, 'r') as f:
        data = json.load(f)

    results = {
        'total_turns': len(data.get('turns', [])),
        'total_tokens': data.get('total_tokens_used', 0),
    }

    # Calculate turn durations and decision times
    turns = data.get('turns', [])
    if turns:
        durations = [t.get('duration_seconds', 0) for t in turns]
        decision_times = [t.get('total_decision_time', 0) for t in turns]

        results['avg_turn_duration'] = sum(durations) / len(durations) if durations else 0
        results['avg_decision_time_per_turn'] = sum(decision_times) / len(decision_times) if decision_times else 0
        results['turn_durations'] = durations

    return results


def print_summary(exp_metrics: dict, game_metrics: dict, game_data: dict):
    """Print a nice summary of the metrics."""
    print("\n" + "=" * 60)
    print("AGENT RUN METRICS SUMMARY")
    print("=" * 60)

    # Total API calls
    total_calls = exp_metrics.get('total_api_calls', 0)
    print(f"\n📊 API CALLS")
    print(f"   Total API calls:        {total_calls}")

    if exp_metrics.get('calls_per_module'):
        print(f"   Calls per module:")
        for module, count in exp_metrics['calls_per_module'].items():
            print(f"      - {module}: {count}")

    # Token usage
    print(f"\n🔤 TOKEN USAGE")
    print(f"   Total tokens:           {exp_metrics.get('total_tokens', 0):,}")
    print(f"   Prompt tokens:          {exp_metrics.get('prompt_tokens', 0):,}")
    print(f"   Completion tokens:      {exp_metrics.get('completion_tokens', 0):,}")

    # Turn info
    total_turns = (exp_metrics.get('total_turns') or
                   game_metrics.get('total_turns') or
                   game_data.get('total_turns') or 0)

    print(f"\n🎮 GAME INFO")
    print(f"   Total turns:            {total_turns}")
    print(f"   Outcome:                {exp_metrics.get('outcome', 'unknown')}")

    # Calculate API calls per turn
    if total_turns > 0 and total_calls > 0:
        calls_per_turn = total_calls / total_turns
        print(f"   API calls per turn:     {calls_per_turn:.1f}")

    # Turn duration
    avg_duration = (game_data.get('avg_turn_duration') or
                    game_metrics.get('avg_turn_duration') or 0)

    print(f"\n⏱️  TIMING")
    print(f"   Avg turn duration:      {avg_duration:.2f} seconds")

    if game_metrics.get('min_turn_duration'):
        print(f"   Min turn duration:      {game_metrics['min_turn_duration']:.2f} seconds")
        print(f"   Max turn duration:      {game_metrics['max_turn_duration']:.2f} seconds")

    if exp_metrics.get('total_decision_time'):
        print(f"   Total decision time:    {exp_metrics['total_decision_time']:.2f} seconds")

    print("\n" + "=" * 60)


def main():
    # Default work directory
    work_dir = "./runs"

    if len(sys.argv) > 1:
        work_dir = sys.argv[1]

    print(f"Looking for metrics in: {work_dir}")

    # Find metrics files
    exp_file = find_latest_metrics_file(f"{work_dir}/experiment_metrics", "exp_*.json")
    game_metrics_file = find_latest_metrics_file(f"{work_dir}/metrics", "game_metrics_*.json")
    game_data_file = find_latest_metrics_file(f"{work_dir}/game_data", "game_data_*.json")

    exp_metrics = {}
    game_metrics = {}
    game_data = {}

    if exp_file:
        print(f"Found experiment metrics: {exp_file.name}")
        exp_metrics = analyze_experiment_metrics(exp_file)
    else:
        print("No experiment_metrics file found")

    if game_metrics_file:
        print(f"Found game metrics: {game_metrics_file.name}")
        game_metrics = analyze_game_metrics(game_metrics_file)
    else:
        print("No game_metrics file found")

    if game_data_file:
        print(f"Found game data: {game_data_file.name}")
        game_data = analyze_game_data(game_data_file)
    else:
        print("No game_data file found")

    if not any([exp_metrics, game_metrics, game_data]):
        print("\nNo metrics files found! Run an experiment first.")
        print(f"Expected directories: {work_dir}/experiment_metrics/, {work_dir}/metrics/, {work_dir}/game_data/")
        return

    print_summary(exp_metrics, game_metrics, game_data)


if __name__ == "__main__":
    main()
