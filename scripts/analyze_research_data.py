#!/usr/bin/env python3
"""Analyze research data from experiments."""

import os
import sys
import json
import argparse
from typing import Dict, List, Any, Optional
from collections import defaultdict
from datetime import datetime
import statistics


def load_json_files(directory: str, prefix: str = "") -> List[Dict]:
    """Load all JSON files from a directory with optional prefix filter."""
    records = []
    if not os.path.exists(directory):
        return records

    for filename in os.listdir(directory):
        if filename.endswith('.json') and (not prefix or filename.startswith(prefix)):
            filepath = os.path.join(directory, filename)
            with open(filepath, 'r') as f:
                try:
                    records.append(json.load(f))
                except json.JSONDecodeError:
                    print(f"Warning: Could not parse {filepath}")
    return records


def analyze_rq1_vision(data_dir: str) -> Dict:
    """Analyze RQ1: Vision Accuracy data."""
    vision_dir = os.path.join(data_dir, 'rq1_vision')
    records = load_json_files(vision_dir, 'vision_')

    results = {
        "total_extractions": len(records),
        "annotated_extractions": 0,
        "field_accuracy": {},
        "error_distribution": defaultdict(int),
        "ablation_results": {},
    }

    field_stats = defaultdict(lambda: {"correct": 0, "total": 0, "errors": []})

    for record in records:
        if not record.get("is_annotated"):
            continue

        results["annotated_extractions"] += 1
        extracted = record.get("extracted_values", {})
        ground_truth = record.get("ground_truth", {})
        errors = record.get("errors", [])

        # Count errors by type
        for error in errors:
            error_type = error.get("error_type", "unknown")
            results["error_distribution"][error_type] += 1

            # Track per-field errors
            field = error.get("field", "unknown")
            field_stats[field]["errors"].append(error)

        # Calculate per-field accuracy
        for field_name in extracted.keys():
            if field_name in ground_truth:
                field_stats[field_name]["total"] += 1

                # Check if this field has an error
                has_error = any(e.get("field") == field_name for e in errors)
                if not has_error:
                    field_stats[field_name]["correct"] += 1

    # Calculate final accuracy metrics
    for field_name, stats in field_stats.items():
        if stats["total"] > 0:
            accuracy = stats["correct"] / stats["total"]
            results["field_accuracy"][field_name] = {
                "correct": stats["correct"],
                "total": stats["total"],
                "accuracy": round(accuracy * 100, 1),
            }

    return results


def analyze_rq2_actions(data_dir: str) -> Dict:
    """Analyze RQ2: Action Execution Reliability data."""
    action_dir = os.path.join(data_dir, 'rq2_actions')
    records = load_json_files(action_dir, 'action_')

    results = {
        "total_actions": len(records),
        "successful_actions": 0,
        "failed_actions": 0,
        "success_rate": 0.0,
        "action_type_metrics": defaultdict(lambda: {"total": 0, "success": 0, "rate": 0.0}),
        "timing_stats": {},
        "failure_distribution": defaultdict(int),
        "recovery_stats": {
            "failures_detected_by_reflection": 0,
            "failures_retried": 0,
            "successful_retries": 0,
        },
    }

    # Collect timing data
    timing_data = {
        "mouse_duration": [],
        "click_to_effect_delay": [],
        "total_execution_time": [],
    }

    for record in records:
        action_type = record.get("action_type", "unknown")
        success = record.get("success", True)

        # Count success/failure
        if success:
            results["successful_actions"] += 1
        else:
            results["failed_actions"] += 1
            failure_type = record.get("failure_type", "unknown")
            results["failure_distribution"][failure_type] += 1

        # Per-action type metrics
        results["action_type_metrics"][action_type]["total"] += 1
        if success:
            results["action_type_metrics"][action_type]["success"] += 1

        # Timing data
        timing = record.get("timing", {})
        if timing.get("mouse_duration", 0) > 0:
            timing_data["mouse_duration"].append(timing["mouse_duration"])
        if timing.get("click_to_effect_delay", 0) > 0:
            timing_data["click_to_effect_delay"].append(timing["click_to_effect_delay"])
        if timing.get("total_execution_time", 0) > 0:
            timing_data["total_execution_time"].append(timing["total_execution_time"])

        # Recovery stats
        recovery = record.get("recovery", {})
        if recovery.get("was_retried"):
            results["recovery_stats"]["failures_retried"] += 1
            if recovery.get("detected_by_self_reflection"):
                results["recovery_stats"]["failures_detected_by_reflection"] += 1
            if recovery.get("recovery_successful"):
                results["recovery_stats"]["successful_retries"] += 1

    # Calculate success rates
    if results["total_actions"] > 0:
        results["success_rate"] = round(
            results["successful_actions"] / results["total_actions"] * 100, 1
        )

    for action_type, metrics in results["action_type_metrics"].items():
        if metrics["total"] > 0:
            metrics["rate"] = round(metrics["success"] / metrics["total"] * 100, 1)

    # Calculate timing statistics
    for metric_name, values in timing_data.items():
        if values:
            results["timing_stats"][metric_name] = {
                "mean": round(statistics.mean(values), 3),
                "std": round(statistics.stdev(values), 3) if len(values) > 1 else 0,
                "min": round(min(values), 3),
                "max": round(max(values), 3),
                "count": len(values),
            }

    return results


def analyze_rq3_reasoning(data_dir: str) -> Dict:
    """Analyze RQ3: Strategic Reasoning Quality data."""
    reasoning_dir = os.path.join(data_dir, 'rq3_reasoning')

    # Load turn efficiency records
    turn_records = load_json_files(reasoning_dir, 'turn_')
    decision_records = load_json_files(reasoning_dir, 'decision_')

    results = {
        "total_turns": len(turn_records),
        "total_decisions": len(decision_records),
        "reviewed_decisions": 0,
        "efficiency_metrics": {},
        "priority_adherence": 0.0,
        "expert_review_summary": {},
        "conditional_analysis": {},
    }

    # Analyze turn efficiency
    mana_wasted = []
    missed_attacks = []
    mana_efficiency = []
    attack_efficiency = []
    priority_followed = 0

    for turn in turn_records:
        mana = turn.get("mana", {})
        attacks = turn.get("attacks", {})
        priority = turn.get("priority", {})

        mana_wasted.append(mana.get("wasted", 0))
        missed_attacks.append(attacks.get("missed_attacks", 0))
        mana_efficiency.append(mana.get("efficiency", 0))
        attack_efficiency.append(attacks.get("efficiency", 0))

        if (priority.get("lethal_check") and
            priority.get("attack_priority") and
            priority.get("play_priority")):
            priority_followed += 1

    if turn_records:
        results["efficiency_metrics"] = {
            "avg_mana_wasted": round(statistics.mean(mana_wasted), 2),
            "avg_missed_attacks": round(statistics.mean(missed_attacks), 2),
            "avg_mana_efficiency": round(statistics.mean(mana_efficiency) * 100, 1),
            "avg_attack_efficiency": round(statistics.mean(attack_efficiency) * 100, 1),
        }
        results["priority_adherence"] = round(priority_followed / len(turn_records) * 100, 1)

    # Analyze decision points
    expert_scores = defaultdict(list)
    verified_decisions = 0
    verified_good_decisions = 0

    for decision in decision_records:
        expert_review = decision.get("expert_review", {})
        if expert_review.get("is_reviewed"):
            results["reviewed_decisions"] += 1
            category = expert_review.get("category", "other")
            score = expert_review.get("score", 0)
            expert_scores[category].append(score)

        vision_verification = decision.get("vision_verification", {})
        if vision_verification.get("verified_correct"):
            verified_decisions += 1
            if expert_review.get("score", 0) >= 0:
                verified_good_decisions += 1

    # Expert review summary
    for category, scores in expert_scores.items():
        if scores:
            results["expert_review_summary"][category] = {
                "count": len(scores),
                "avg_score": round(statistics.mean(scores), 2),
                "agree": sum(1 for s in scores if s == 1),
                "acceptable": sum(1 for s in scores if s == 0),
                "disagree": sum(1 for s in scores if s == -1),
            }

    # Conditional analysis
    if verified_decisions > 0:
        results["conditional_analysis"] = {
            "verified_correct_vision": verified_decisions,
            "good_decisions": verified_good_decisions,
            "reasoning_accuracy": round(verified_good_decisions / verified_decisions * 100, 1),
        }

    return results


def load_export_summary(data_dir: str) -> Optional[Dict]:
    """Load the main export summary if available."""
    for filename in os.listdir(data_dir):
        if filename.startswith("research_data_export_") and filename.endswith(".json"):
            filepath = os.path.join(data_dir, filename)
            with open(filepath, 'r') as f:
                return json.load(f)
    return None


def generate_report(data_dir: str) -> str:
    """Generate a comprehensive analysis report."""
    report = []
    report.append("# Research Data Analysis Report")
    report.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append(f"\nData Directory: {data_dir}")

    # Load export summary if available
    export_summary = load_export_summary(data_dir)
    if export_summary:
        session_info = export_summary.get("session_info", {})
        report.append(f"\n## Session Information")
        report.append(f"- Session ID: {session_info.get('session_id', 'N/A')}")
        report.append(f"- Experiment: {session_info.get('experiment_name', 'N/A')}")
        report.append(f"- Type: {session_info.get('experiment_type', 'N/A')}")
        ablation = session_info.get("ablation_config", {})
        if ablation:
            report.append(f"- Ablation Config: {json.dumps(ablation, indent=2)}")

    # RQ1: Vision Accuracy
    report.append("\n---")
    report.append("\n## RQ1: Vision Accuracy")
    rq1 = analyze_rq1_vision(data_dir)

    report.append(f"\n### Overview")
    report.append(f"- Total Extractions: {rq1['total_extractions']}")
    report.append(f"- Annotated: {rq1['annotated_extractions']}")

    if rq1['field_accuracy']:
        report.append(f"\n### Per-Field Accuracy")
        report.append("| Field | Correct | Total | Accuracy |")
        report.append("|-------|---------|-------|----------|")
        for field, stats in sorted(rq1['field_accuracy'].items()):
            report.append(f"| {field} | {stats['correct']} | {stats['total']} | {stats['accuracy']}% |")

    if rq1['error_distribution']:
        report.append(f"\n### Error Distribution")
        for error_type, count in sorted(rq1['error_distribution'].items()):
            report.append(f"- {error_type}: {count}")

    # RQ2: Action Execution
    report.append("\n---")
    report.append("\n## RQ2: Action Execution Reliability")
    rq2 = analyze_rq2_actions(data_dir)

    report.append(f"\n### Overview")
    report.append(f"- Total Actions: {rq2['total_actions']}")
    report.append(f"- Successful: {rq2['successful_actions']}")
    report.append(f"- Failed: {rq2['failed_actions']}")
    report.append(f"- Success Rate: {rq2['success_rate']}%")

    if rq2['action_type_metrics']:
        report.append(f"\n### Per-Action Type Success Rates")
        report.append("| Action Type | Success | Total | Rate |")
        report.append("|-------------|---------|-------|------|")
        for action_type, metrics in sorted(rq2['action_type_metrics'].items()):
            report.append(f"| {action_type} | {metrics['success']} | {metrics['total']} | {metrics['rate']}% |")

    if rq2['timing_stats']:
        report.append(f"\n### Timing Statistics (seconds)")
        report.append("| Metric | Mean | Std | Min | Max | Count |")
        report.append("|--------|------|-----|-----|-----|-------|")
        for metric, stats in rq2['timing_stats'].items():
            report.append(f"| {metric} | {stats['mean']} | {stats['std']} | {stats['min']} | {stats['max']} | {stats['count']} |")

    if rq2['failure_distribution']:
        report.append(f"\n### Failure Distribution")
        for failure_type, count in sorted(rq2['failure_distribution'].items()):
            report.append(f"- {failure_type}: {count}")

    recovery = rq2['recovery_stats']
    if recovery['failures_retried'] > 0:
        report.append(f"\n### Recovery Statistics")
        report.append(f"- Failures Retried: {recovery['failures_retried']}")
        report.append(f"- Detected by Self-Reflection: {recovery['failures_detected_by_reflection']}")
        report.append(f"- Successful Retries: {recovery['successful_retries']}")

    # RQ3: Strategic Reasoning
    report.append("\n---")
    report.append("\n## RQ3: Strategic Reasoning Quality")
    rq3 = analyze_rq3_reasoning(data_dir)

    report.append(f"\n### Overview")
    report.append(f"- Total Turns Analyzed: {rq3['total_turns']}")
    report.append(f"- Total Decision Points: {rq3['total_decisions']}")
    report.append(f"- Expert Reviewed: {rq3['reviewed_decisions']}")

    if rq3['efficiency_metrics']:
        report.append(f"\n### Efficiency Metrics (per turn averages)")
        eff = rq3['efficiency_metrics']
        report.append(f"- Mana Wasted: {eff.get('avg_mana_wasted', 'N/A')}")
        report.append(f"- Missed Attacks: {eff.get('avg_missed_attacks', 'N/A')}")
        report.append(f"- Mana Efficiency: {eff.get('avg_mana_efficiency', 'N/A')}%")
        report.append(f"- Attack Efficiency: {eff.get('avg_attack_efficiency', 'N/A')}%")

    report.append(f"\n### Priority Adherence")
    report.append(f"- Following Lethal > Attack > Play > End: {rq3['priority_adherence']}%")

    if rq3['expert_review_summary']:
        report.append(f"\n### Expert Review Summary")
        report.append("| Category | Count | Avg Score | Agree | Acceptable | Disagree |")
        report.append("|----------|-------|-----------|-------|------------|----------|")
        for category, stats in sorted(rq3['expert_review_summary'].items()):
            report.append(f"| {category} | {stats['count']} | {stats['avg_score']} | {stats['agree']} | {stats['acceptable']} | {stats['disagree']} |")

    if rq3['conditional_analysis']:
        report.append(f"\n### Conditional Analysis (Vision Verified Correct)")
        cond = rq3['conditional_analysis']
        report.append(f"- Decisions with Verified Vision: {cond.get('verified_correct_vision', 0)}")
        report.append(f"- Good Decisions: {cond.get('good_decisions', 0)}")
        report.append(f"- Reasoning Accuracy: {cond.get('reasoning_accuracy', 0)}%")

    report.append("\n---")
    report.append("\n## Recommendations")

    # Add recommendations based on analysis
    recommendations = []

    if rq1['annotated_extractions'] < rq1['total_extractions'] * 0.5:
        recommendations.append("- More vision annotations needed for accurate RQ1 analysis")

    if rq2.get('success_rate', 100) < 90:
        recommendations.append("- Action execution reliability needs improvement")
        if rq2['failure_distribution']:
            top_failure = max(rq2['failure_distribution'].items(), key=lambda x: x[1])
            recommendations.append(f"  - Most common failure: {top_failure[0]} ({top_failure[1]} occurrences)")

    if rq3.get('priority_adherence', 100) < 80:
        recommendations.append("- Strategic priority adherence is low - review action planning prompts")

    if rq3['reviewed_decisions'] < rq3['total_decisions'] * 0.2:
        recommendations.append("- More expert reviews needed for RQ3 analysis")

    if not recommendations:
        recommendations.append("- Data collection looks good! Continue gathering more samples.")

    for rec in recommendations:
        report.append(rec)

    return "\n".join(report)


def main():
    parser = argparse.ArgumentParser(description="Analyze research data from Hearthstone agent experiments")
    parser.add_argument("data_dir", help="Path to research_data directory")
    parser.add_argument("--output", "-o", help="Output file for report (default: stdout)")
    parser.add_argument("--format", "-f", choices=["md", "json"], default="md",
                        help="Output format (default: md)")

    args = parser.parse_args()

    if not os.path.exists(args.data_dir):
        print(f"Error: Directory not found: {args.data_dir}")
        sys.exit(1)

    if args.format == "json":
        # Output raw analysis data as JSON
        results = {
            "rq1_vision": analyze_rq1_vision(args.data_dir),
            "rq2_actions": analyze_rq2_actions(args.data_dir),
            "rq3_reasoning": analyze_rq3_reasoning(args.data_dir),
        }
        output = json.dumps(results, indent=2)
    else:
        # Generate markdown report
        output = generate_report(args.data_dir)

    if args.output:
        with open(args.output, 'w') as f:
            f.write(output)
        print(f"Report written to: {args.output}")
    else:
        print(output)


if __name__ == "__main__":
    main()
