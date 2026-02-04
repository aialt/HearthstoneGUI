#!/usr/bin/env python3
"""Annotation tool for research data."""

import os
import sys
import json
import argparse
from typing import Dict, List, Optional


def load_annotation_file(filepath: str) -> Optional[Dict]:
    """Load an annotation template file."""
    try:
        with open(filepath, 'r') as f:
            return json.load(f)
    except (json.JSONDecodeError, FileNotFoundError) as e:
        print(f"Error loading {filepath}: {e}")
        return None


def save_annotation_file(filepath: str, data: Dict) -> bool:
    """Save annotation data to file."""
    try:
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        return True
    except Exception as e:
        print(f"Error saving {filepath}: {e}")
        return False


def display_vision_annotation(data: Dict) -> None:
    """Display vision annotation data for review."""
    print("\n" + "=" * 60)
    print("VISION EXTRACTION ANNOTATION")
    print("=" * 60)
    print(f"Record ID: {data.get('record_id', 'N/A')}")
    print(f"Screenshot: {data.get('screenshot_path', 'N/A')}")

    print("\nExtracted Values:")
    extracted = data.get("extracted_values", {})
    for key, value in extracted.items():
        print(f"  {key}: {value}")

    print("\nCurrent Ground Truth:")
    ground_truth = data.get("ground_truth", {})
    for key, value in ground_truth.items():
        if value is not None:
            print(f"  {key}: {value}")


def annotate_vision(data: Dict) -> Dict:
    """Interactive annotation for vision extraction."""
    display_vision_annotation(data)

    print("\n" + "-" * 60)
    print("Enter ground truth values (press Enter to skip, 'q' to finish)")
    print("-" * 60)

    ground_truth = data.get("ground_truth", {})
    extracted = data.get("extracted_values", {})

    fields = [
        ("player_health", "int", "Player Health"),
        ("opponent_health", "int", "Opponent Health"),
        ("player_armor", "int", "Player Armor"),
        ("opponent_armor", "int", "Opponent Armor"),
        ("current_mana", "str", "Current Mana (e.g., 5/7)"),
        ("max_mana", "int", "Max Mana"),
        ("cards_in_hand", "int", "Cards in Hand"),
        ("playable_cards", "list", "Playable Cards (comma-separated, e.g., 0,2,3)"),
        ("attackable_minions", "list", "Attackable Minions (comma-separated)"),
    ]

    for field_key, field_type, field_name in fields:
        current = ground_truth.get(field_key)
        extracted_val = extracted.get(field_key, "N/A")

        prompt = f"{field_name} [extracted: {extracted_val}]"
        if current is not None:
            prompt += f" [current: {current}]"
        prompt += ": "

        user_input = input(prompt).strip()

        if user_input.lower() == 'q':
            break
        elif user_input:
            try:
                if field_type == "int":
                    ground_truth[field_key] = int(user_input)
                elif field_type == "list":
                    if user_input.lower() == "none" or user_input == "":
                        ground_truth[field_key] = []
                    else:
                        ground_truth[field_key] = [int(x.strip()) for x in user_input.split(",")]
                else:
                    ground_truth[field_key] = user_input
            except ValueError as e:
                print(f"Invalid input: {e}")

    # Add notes
    notes = input("\nNotes (optional): ").strip()
    if notes:
        data["notes"] = notes

    data["ground_truth"] = ground_truth
    return data


def display_decision_annotation(data: Dict) -> None:
    """Display decision annotation data for review."""
    print("\n" + "=" * 60)
    print("DECISION POINT ANNOTATION")
    print("=" * 60)
    print(f"Decision ID: {data.get('decision_id', 'N/A')}")

    print("\nGame State:")
    game_state = data.get("game_state", {})
    for key, value in game_state.items():
        print(f"  {key}: {value}")

    print(f"\nAction Taken: {data.get('action_taken', 'N/A')}")
    print(f"\nReasoning:")
    reasoning = data.get("reasoning", "")
    # Wrap long reasoning text
    for i in range(0, len(reasoning), 70):
        print(f"  {reasoning[i:i+70]}")


def annotate_decision(data: Dict) -> Dict:
    """Interactive annotation for decision points."""
    display_decision_annotation(data)

    print("\n" + "-" * 60)
    print("Expert Review")
    print("-" * 60)

    # Score input
    print("\nScore the decision:")
    print("  1 = Agree (good decision)")
    print("  0 = Acceptable (not optimal but reasonable)")
    print(" -1 = Disagree (bad decision)")

    while True:
        score_input = input("Score [-1, 0, 1]: ").strip()
        if score_input in ["-1", "0", "1"]:
            data["expert_score"] = int(score_input)
            break
        elif score_input.lower() == 'q':
            return data
        else:
            print("Please enter -1, 0, or 1")

    # Category input
    print("\nCategory:")
    print("  1 = target_selection")
    print("  2 = sequencing")
    print("  3 = lethal_recognition")
    print("  4 = other")

    categories = {
        "1": "target_selection",
        "2": "sequencing",
        "3": "lethal_recognition",
        "4": "other",
    }

    while True:
        cat_input = input("Category [1-4]: ").strip()
        if cat_input in categories:
            data["category"] = categories[cat_input]
            break
        elif cat_input.lower() == 'q':
            return data
        else:
            print("Please enter 1-4")

    # Notes
    notes = input("\nNotes (optional): ").strip()
    if notes:
        data["notes"] = notes

    return data


def find_annotation_files(annotation_dir: str) -> Dict[str, List[str]]:
    """Find all annotation files in directory."""
    files = {
        "vision": [],
        "decision": [],
    }

    if not os.path.exists(annotation_dir):
        return files

    for filename in os.listdir(annotation_dir):
        filepath = os.path.join(annotation_dir, filename)
        if filename.startswith("annotate_vision_") and filename.endswith(".json"):
            files["vision"].append(filepath)
        elif filename.startswith("review_decision_") and filename.endswith(".json"):
            files["decision"].append(filepath)

    files["vision"].sort()
    files["decision"].sort()

    return files


def check_completion_status(files: Dict[str, List[str]]) -> Dict:
    """Check annotation completion status."""
    status = {
        "vision_total": len(files["vision"]),
        "vision_completed": 0,
        "decision_total": len(files["decision"]),
        "decision_completed": 0,
    }

    for filepath in files["vision"]:
        data = load_annotation_file(filepath)
        if data:
            gt = data.get("ground_truth", {})
            # Check if at least some ground truth is filled
            if any(v is not None for v in gt.values()):
                status["vision_completed"] += 1

    for filepath in files["decision"]:
        data = load_annotation_file(filepath)
        if data and data.get("expert_score") is not None and data.get("category"):
            status["decision_completed"] += 1

    return status


def main():
    parser = argparse.ArgumentParser(description="Annotate research data for ground truth and expert review")
    parser.add_argument("annotation_dir", help="Path to annotations directory")
    parser.add_argument("--type", "-t", choices=["vision", "decision", "all"], default="all",
                        help="Type of annotations to work on")
    parser.add_argument("--status", "-s", action="store_true",
                        help="Show annotation status only")

    args = parser.parse_args()

    if not os.path.exists(args.annotation_dir):
        print(f"Error: Directory not found: {args.annotation_dir}")
        sys.exit(1)

    files = find_annotation_files(args.annotation_dir)

    if args.status:
        status = check_completion_status(files)
        print("\n" + "=" * 40)
        print("ANNOTATION STATUS")
        print("=" * 40)
        print(f"Vision Annotations: {status['vision_completed']}/{status['vision_total']}")
        print(f"Decision Reviews: {status['decision_completed']}/{status['decision_total']}")

        vision_pct = (status['vision_completed'] / max(1, status['vision_total'])) * 100
        decision_pct = (status['decision_completed'] / max(1, status['decision_total'])) * 100
        print(f"\nProgress: Vision {vision_pct:.0f}%, Decisions {decision_pct:.0f}%")
        return

    # Interactive annotation loop
    print("\n" + "=" * 60)
    print("RESEARCH DATA ANNOTATION TOOL")
    print("=" * 60)
    print(f"\nAnnotation directory: {args.annotation_dir}")
    print(f"Vision files: {len(files['vision'])}")
    print(f"Decision files: {len(files['decision'])}")

    if args.type in ["vision", "all"] and files["vision"]:
        print(f"\n--- Vision Annotations ---")
        for i, filepath in enumerate(files["vision"]):
            data = load_annotation_file(filepath)
            if not data:
                continue

            print(f"\nFile {i+1}/{len(files['vision'])}: {os.path.basename(filepath)}")
            proceed = input("Annotate this file? [y/n/q]: ").strip().lower()

            if proceed == 'q':
                break
            elif proceed == 'y':
                updated_data = annotate_vision(data)
                if save_annotation_file(filepath, updated_data):
                    print("Saved!")
                else:
                    print("Save failed!")

    if args.type in ["decision", "all"] and files["decision"]:
        print(f"\n--- Decision Reviews ---")
        for i, filepath in enumerate(files["decision"]):
            data = load_annotation_file(filepath)
            if not data:
                continue

            print(f"\nFile {i+1}/{len(files['decision'])}: {os.path.basename(filepath)}")
            proceed = input("Review this decision? [y/n/q]: ").strip().lower()

            if proceed == 'q':
                break
            elif proceed == 'y':
                updated_data = annotate_decision(data)
                if save_annotation_file(filepath, updated_data):
                    print("Saved!")
                else:
                    print("Save failed!")

    print("\nAnnotation session complete!")

    # Show final status
    status = check_completion_status(files)
    print(f"\nFinal Status:")
    print(f"  Vision: {status['vision_completed']}/{status['vision_total']}")
    print(f"  Decisions: {status['decision_completed']}/{status['decision_total']}")


if __name__ == "__main__":
    main()
