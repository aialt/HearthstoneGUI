#!/usr/bin/env python3
"""Analyze experiment results and generate reports."""

import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple
from collections import defaultdict
import glob

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

# Try to import pandas for better data handling
try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False
    print("Warning: pandas not installed. Some features may be limited.")


@dataclass
class TurnData:
    """Data for a single turn."""
    turn_number: int
    duration_seconds: float = 0.0
    mana_available: int = 0
    mana_spent: int = 0
    mana_efficiency_percent: float = 0.0
    cards_played: int = 0
    damage_dealt: int = 0
    decision_cycles: int = 0
    player_health_start: int = 30
    player_health_end: int = 30
    opponent_health_start: int = 30
    opponent_health_end: int = 30
    strategic_mode: str = "BALANCED"


@dataclass
class GameResult:
    """Container for a single game result parsed from logs."""
    # Source identification
    run_path: str = ""
    game_id: str = ""

    # Experiment info (from experiment_metrics)
    experiment_name: str = ""
    experiment_type: str = ""
    llm_model: str = ""

    # Game outcome
    outcome: str = "unknown"
    total_turns: int = 0
    duration_seconds: float = 0.0
    final_player_health: int = 0
    final_opponent_health: int = 0

    # Turn-by-turn data (from game_metrics)
    turns: List[TurnData] = field(default_factory=list)

    # Aggregated efficiency (from game_metrics)
    avg_turn_duration: float = 0.0
    avg_decision_cycles_per_turn: float = 0.0
    avg_mana_efficiency: float = 0.0
    avg_attack_efficiency: float = 0.0
    avg_cards_per_turn: float = 0.0
    avg_damage_per_turn: float = 0.0
    total_mana_spent: int = 0
    total_mana_wasted: int = 0
    total_cards_played: int = 0
    total_damage_dealt: int = 0
    total_decision_cycles: int = 0

    # Action distribution (from experiment_metrics)
    actions: Dict[str, int] = field(default_factory=dict)
    action_percentages: Dict[str, float] = field(default_factory=dict)

    # LLM usage (from experiment_metrics)
    total_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    num_llm_calls: int = 0
    avg_tokens_per_call: float = 0.0
    llm_calls_per_module: Dict[str, int] = field(default_factory=dict)
    tokens_per_module: Dict[str, int] = field(default_factory=dict)

    # Timing (from experiment_metrics)
    total_decision_time: float = 0.0
    avg_decision_time: float = 0.0
    min_decision_time: float = 0.0
    max_decision_time: float = 0.0
    module_avg_times: Dict[str, float] = field(default_factory=dict)

    # Errors (from experiment_metrics)
    total_errors: int = 0
    action_parse_errors: int = 0
    action_execution_errors: int = 0
    llm_errors: int = 0
    vision_errors: int = 0
    error_rate: float = 0.0

    # Game complexity (from experiment_metrics)
    avg_cards_in_hand: float = 0.0
    avg_minions_on_board: float = 0.0
    avg_enemy_minions: float = 0.0
    avg_playable_cards: float = 0.0
    max_board_complexity: int = 0
    decision_points: int = 0

    # Vision/Screenshot data
    num_screenshots_processed: int = 0
    num_vision_sessions: int = 0

    # Checkpoint data
    num_checkpoints: int = 0
    checkpoint_interval_avg: float = 0.0

    # Raw data for advanced analysis
    raw_game_metrics: Dict = field(default_factory=dict)
    raw_experiment_metrics: Dict = field(default_factory=dict)


class RunDiscovery:
    """Discovers and catalogs run directories and their log files."""

    def __init__(self, base_dir: str = "runs"):
        self.base_dir = Path(base_dir)

    def find_all_runs(self) -> List[Path]:
        """Find all run directories (directories with timestamps or metrics)."""
        runs = []

        if not self.base_dir.exists():
            print(f"Warning: Base directory {self.base_dir} does not exist")
            return runs

        # Look for directories containing metrics subdirectories
        for path in self.base_dir.rglob("*"):
            if path.is_dir():
                # Check if this looks like a run directory
                has_metrics = (path / "metrics").exists()
                has_exp_metrics = (path / "experiment_metrics").exists()
                has_checkpoints = (path / "checkpoints").exists()
                has_analysis = (path / "hearthstone_analysis").exists()

                if any([has_metrics, has_exp_metrics, has_checkpoints, has_analysis]):
                    runs.append(path)

        # Also check if the base dir itself is a run
        if any([
            (self.base_dir / "metrics").exists(),
            (self.base_dir / "experiment_metrics").exists(),
        ]):
            runs.append(self.base_dir)

        return sorted(set(runs))

    def get_run_contents(self, run_path: Path) -> Dict[str, List[Path]]:
        """Get all log files in a run directory organized by type."""
        contents = {
            "game_metrics": [],
            "experiment_metrics": [],
            "game_data": [],  # Comprehensive game data from GameDataCollector
            "checkpoints": [],
            "vision_sessions": [],
            "logs": [],
        }

        # Game metrics (from performance_metrics.py)
        metrics_dir = run_path / "metrics"
        if metrics_dir.exists():
            contents["game_metrics"] = sorted(metrics_dir.glob("game_metrics_*.json"))

        # Experiment metrics (from experiment_metrics.py)
        exp_dir = run_path / "experiment_metrics"
        if exp_dir.exists():
            contents["experiment_metrics"] = sorted(exp_dir.glob("exp_*.json"))

        # Comprehensive game data (from game_data_collector.py)
        game_data_dir = run_path / "game_data"
        if game_data_dir.exists():
            contents["game_data"] = sorted(game_data_dir.glob("game_data_*.json"))

        # Checkpoints
        ckpt_dir = run_path / "checkpoints"
        if ckpt_dir.exists():
            contents["checkpoints"] = sorted(ckpt_dir.glob("checkpoint_*.json"))

        # Vision sessions
        vision_dir = run_path / "hearthstone_analysis" / "cropped_regions"
        if vision_dir.exists():
            contents["vision_sessions"] = sorted([
                d for d in vision_dir.iterdir()
                if d.is_dir() and d.name.startswith("session_")
            ])

        # General logs
        logs_dir = run_path / "logs"
        if logs_dir.exists():
            contents["logs"] = sorted(logs_dir.glob("*.md"))

        return contents


class LogParser:
    """Parses different types of log files."""

    @staticmethod
    def parse_game_metrics(filepath: Path) -> Optional[Dict]:
        """Parse a game_metrics_*.json file from PerformanceMetrics."""
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            return data
        except Exception as e:
            print(f"Error parsing game metrics {filepath}: {e}")
            return None

    @staticmethod
    def parse_experiment_metrics(filepath: Path) -> Optional[Dict]:
        """Parse an exp_*.json file from ExperimentMetricsTracker."""
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            return data
        except Exception as e:
            print(f"Error parsing experiment metrics {filepath}: {e}")
            return None

    @staticmethod
    def parse_game_data(filepath: Path) -> Optional[Dict]:
        """Parse a game_data_*.json file from GameDataCollector."""
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            return data
        except Exception as e:
            print(f"Error parsing game data {filepath}: {e}")
            return None

    @staticmethod
    def parse_checkpoint(filepath: Path) -> Optional[Dict]:
        """Parse a checkpoint_*.json file."""
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            return data
        except Exception as e:
            print(f"Error parsing checkpoint {filepath}: {e}")
            return None

    @staticmethod
    def parse_vision_session(session_dir: Path) -> Optional[Dict]:
        """Parse a vision session directory's metadata."""
        metadata_file = session_dir / "metadata.json"
        if metadata_file.exists():
            try:
                with open(metadata_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                print(f"Error parsing vision metadata {metadata_file}: {e}")

        # Count files even without metadata
        return {
            "session_dir": str(session_dir),
            "num_images": len(list(session_dir.glob("*.jpg"))) + len(list(session_dir.glob("*.png"))),
        }


class ResultsLoader:
    """Load and combine experiment results from all log sources."""

    def __init__(self, base_dir: str = "runs"):
        self.base_dir = Path(base_dir)
        self.discovery = RunDiscovery(base_dir)
        self.parser = LogParser()

    def load_run(self, run_path: Path) -> List[GameResult]:
        """Load all game results from a single run directory."""
        contents = self.discovery.get_run_contents(run_path)
        results = []

        # Create a mapping of game_id to results for merging
        games_by_id: Dict[str, GameResult] = {}

        # First, load game metrics (detailed turn data)
        for gm_file in contents["game_metrics"]:
            gm_data = self.parser.parse_game_metrics(gm_file)
            if gm_data:
                game_id = gm_data.get("game_id", gm_file.stem.replace("game_metrics_", ""))
                result = self._create_result_from_game_metrics(gm_data, run_path, game_id)
                games_by_id[game_id] = result

        # Then, load experiment metrics and merge/create
        for em_file in contents["experiment_metrics"]:
            em_data = self.parser.parse_experiment_metrics(em_file)
            if em_data:
                exp_info = em_data.get("experiment_info", {})
                game_id = exp_info.get("game_id", em_file.stem.split("_")[-1])

                if game_id in games_by_id:
                    # Merge with existing
                    self._merge_experiment_metrics(games_by_id[game_id], em_data)
                else:
                    # Create new from experiment metrics
                    result = self._create_result_from_experiment_metrics(em_data, run_path, game_id)
                    games_by_id[game_id] = result

        # Load comprehensive game data (from GameDataCollector) and merge
        for gd_file in contents["game_data"]:
            gd_data = self.parser.parse_game_data(gd_file)
            if gd_data:
                game_info = gd_data.get("game_info", {})
                game_id = game_info.get("game_id", gd_file.stem.replace("game_data_", ""))

                if game_id in games_by_id:
                    # Merge comprehensive data with existing result
                    self._merge_game_data(games_by_id[game_id], gd_data)
                else:
                    # Create new result from game data
                    result = self._create_result_from_game_data(gd_data, run_path, game_id)
                    games_by_id[game_id] = result

        # Add checkpoint info
        num_checkpoints = len(contents["checkpoints"])
        checkpoint_times = []
        for ckpt_file in contents["checkpoints"][:10]:  # Sample first 10
            ckpt_data = self.parser.parse_checkpoint(ckpt_file)
            if ckpt_data and "timestamp" in ckpt_data:
                checkpoint_times.append(ckpt_data["timestamp"])

        # Add vision session info
        num_vision_sessions = len(contents["vision_sessions"])
        total_vision_images = 0
        for session_dir in contents["vision_sessions"]:
            session_data = self.parser.parse_vision_session(session_dir)
            if session_data:
                total_vision_images += session_data.get("num_images", 0)

        # Update all games with checkpoint and vision info
        for game in games_by_id.values():
            game.num_checkpoints = num_checkpoints
            game.num_vision_sessions = num_vision_sessions
            game.num_screenshots_processed = total_vision_images

            if len(checkpoint_times) > 1:
                intervals = [checkpoint_times[i+1] - checkpoint_times[i]
                            for i in range(len(checkpoint_times)-1)]
                game.checkpoint_interval_avg = np.mean(intervals) if intervals else 0.0

        return list(games_by_id.values())

    def _create_result_from_game_data(self, data: Dict, run_path: Path, game_id: str) -> GameResult:
        """Create a GameResult from comprehensive game_data JSON."""
        game_info = data.get("game_info", {})
        outcome_info = data.get("outcome", {})
        mana_stats = data.get("mana_stats", {})
        card_stats = data.get("card_stats", {})
        combat_stats = data.get("combat_stats", {})
        timing_stats = data.get("timing_stats", {})
        llm_stats = data.get("llm_stats", {})
        error_stats = data.get("error_stats", {})

        result = GameResult(
            run_path=str(run_path),
            game_id=game_id,

            # Experiment info
            experiment_name=game_info.get("experiment_name", ""),
            experiment_type=game_info.get("experiment_type", ""),
            llm_model=game_info.get("llm_model", ""),

            # Game outcome
            outcome=outcome_info.get("result", "unknown"),
            total_turns=outcome_info.get("total_turns", 0),
            duration_seconds=game_info.get("duration_seconds", 0.0),
            final_player_health=outcome_info.get("final_player_health", 0),
            final_opponent_health=outcome_info.get("final_opponent_health", 0),

            # Mana stats
            total_mana_spent=mana_stats.get("total_spent", 0),
            avg_mana_efficiency=mana_stats.get("overall_efficiency_percent", 0.0),
            total_mana_wasted=mana_stats.get("total_wasted", 0),

            # Card stats
            total_cards_played=card_stats.get("total_played", 0),
            avg_cards_per_turn=card_stats.get("avg_per_turn", 0.0),

            # Combat stats
            total_damage_dealt=combat_stats.get("total_damage_dealt", 0),
            avg_damage_per_turn=combat_stats.get("avg_damage_per_turn", 0.0),

            # Timing
            total_decision_time=timing_stats.get("total_decision_time", 0.0),
            avg_decision_time=timing_stats.get("avg_decision_time", 0.0),

            # LLM
            total_tokens=llm_stats.get("total_tokens", 0),

            # Errors
            total_errors=error_stats.get("total_errors", 0),
        )

        return result

    def _merge_game_data(self, result: GameResult, data: Dict):
        """Merge comprehensive game_data into an existing GameResult."""
        game_info = data.get("game_info", {})
        outcome_info = data.get("outcome", {})
        mana_stats = data.get("mana_stats", {})
        card_stats = data.get("card_stats", {})
        combat_stats = data.get("combat_stats", {})
        timing_stats = data.get("timing_stats", {})
        llm_stats = data.get("llm_stats", {})
        error_stats = data.get("error_stats", {})

        # Update experiment info if not set
        if not result.experiment_name:
            result.experiment_name = game_info.get("experiment_name", "")
        if not result.experiment_type:
            result.experiment_type = game_info.get("experiment_type", "")
        if not result.llm_model:
            result.llm_model = game_info.get("llm_model", "")

        # Use more accurate mana stats from game_data
        if mana_stats.get("total_spent", 0) > 0:
            result.total_mana_spent = mana_stats.get("total_spent", result.total_mana_spent)
            result.avg_mana_efficiency = mana_stats.get("overall_efficiency_percent", result.avg_mana_efficiency)
            result.total_mana_wasted = mana_stats.get("total_wasted", result.total_mana_wasted)

        # Use more accurate damage stats from game_data
        if combat_stats.get("total_damage_dealt", 0) > 0:
            result.total_damage_dealt = combat_stats.get("total_damage_dealt", result.total_damage_dealt)
            result.avg_damage_per_turn = combat_stats.get("avg_damage_per_turn", result.avg_damage_per_turn)

        # Update LLM tokens if available
        if llm_stats.get("total_tokens", 0) > 0:
            result.total_tokens = llm_stats.get("total_tokens", result.total_tokens)

    def _create_result_from_game_metrics(self, data: Dict, run_path: Path, game_id: str) -> GameResult:
        """Create a GameResult from game_metrics JSON data."""
        result = GameResult(
            run_path=str(run_path),
            game_id=game_id,
            outcome=data.get("outcome", "unknown"),
            total_turns=data.get("total_turns", 0),
            duration_seconds=data.get("duration_seconds", 0.0),
            final_player_health=data.get("final_player_health", 0),
            final_opponent_health=data.get("final_opponent_health", 0),

            # Aggregated metrics
            avg_turn_duration=data.get("avg_turn_duration_seconds", 0.0),
            avg_decision_cycles_per_turn=data.get("avg_decision_cycles_per_turn", 0.0),
            avg_mana_efficiency=data.get("avg_mana_efficiency_percent", 0.0),
            avg_attack_efficiency=data.get("avg_attack_efficiency_percent", 0.0),
            avg_cards_per_turn=data.get("avg_cards_played_per_turn", 0.0),
            avg_damage_per_turn=data.get("avg_damage_per_turn", 0.0),
            total_mana_spent=data.get("total_mana_spent", 0),
            total_mana_wasted=data.get("total_mana_wasted", 0),
            total_cards_played=data.get("total_cards_played", 0),
            total_damage_dealt=data.get("total_damage_dealt", 0),
            total_decision_cycles=data.get("total_decision_cycles", 0),

            raw_game_metrics=data,
        )

        # Parse turn data
        for turn_data in data.get("turns", []):
            turn = TurnData(
                turn_number=turn_data.get("turn_number", 0),
                duration_seconds=turn_data.get("duration_seconds", 0.0),
                mana_available=turn_data.get("mana_available", 0),
                mana_spent=turn_data.get("mana_spent", 0),
                mana_efficiency_percent=turn_data.get("mana_efficiency_percent", 0.0),
                cards_played=turn_data.get("cards_played", 0),
                damage_dealt=turn_data.get("damage_dealt", 0),
                decision_cycles=turn_data.get("total_decision_cycles", 0),
                player_health_start=turn_data.get("player_health_start", 30),
                player_health_end=turn_data.get("player_health_end", 30),
                opponent_health_start=turn_data.get("opponent_health_start", 30),
                opponent_health_end=turn_data.get("opponent_health_end", 30),
                strategic_mode=turn_data.get("strategic_mode", "BALANCED"),
            )
            result.turns.append(turn)

        return result

    def _create_result_from_experiment_metrics(self, data: Dict, run_path: Path, game_id: str) -> GameResult:
        """Create a GameResult from experiment_metrics JSON data."""
        exp_info = data.get("experiment_info", {})
        game_summary = data.get("game_summary", {})
        efficiency = data.get("efficiency", {})
        llm_usage = data.get("llm_usage", {})
        timing = data.get("timing", {})
        errors = data.get("errors", {})
        complexity = data.get("game_complexity", {})
        actions = data.get("action_distribution", {})
        action_pcts = data.get("action_percentages", {})

        result = GameResult(
            run_path=str(run_path),
            game_id=game_id,

            # Experiment info
            experiment_name=exp_info.get("experiment_name", ""),
            experiment_type=exp_info.get("experiment_type", ""),
            llm_model=exp_info.get("llm_model", ""),

            # Game summary
            outcome=game_summary.get("outcome", "unknown"),
            total_turns=game_summary.get("total_turns", 0),
            duration_seconds=game_summary.get("duration_seconds", 0.0),
            final_player_health=game_summary.get("final_player_health", 0),
            final_opponent_health=game_summary.get("final_opponent_health", 0),

            # Efficiency
            avg_mana_efficiency=efficiency.get("mana_efficiency_percent", 0.0),
            total_mana_spent=efficiency.get("total_mana_spent", 0),
            total_damage_dealt=efficiency.get("total_damage_dealt", 0),
            avg_damage_per_turn=efficiency.get("avg_damage_per_turn", 0.0),
            total_cards_played=efficiency.get("total_cards_played", 0),
            avg_cards_per_turn=efficiency.get("avg_cards_per_turn", 0.0),

            # Actions
            actions=actions,
            action_percentages=action_pcts,

            # LLM usage
            total_tokens=llm_usage.get("total_tokens", 0),
            prompt_tokens=llm_usage.get("total_prompt_tokens", 0),
            completion_tokens=llm_usage.get("total_completion_tokens", 0),
            num_llm_calls=llm_usage.get("num_calls", 0),
            avg_tokens_per_call=llm_usage.get("avg_tokens_per_call", 0.0),
            llm_calls_per_module=llm_usage.get("calls_per_module", {}),
            tokens_per_module=llm_usage.get("tokens_per_module", {}),

            # Timing
            total_decision_time=timing.get("total_decision_time", 0.0),
            avg_decision_time=timing.get("avg_decision_time", 0.0),
            min_decision_time=timing.get("min_decision_time", 0.0),
            max_decision_time=timing.get("max_decision_time", 0.0),
            module_avg_times=timing.get("module_avg_times", {}),

            # Errors
            total_errors=errors.get("total_errors", 0),
            action_parse_errors=errors.get("action_parse_errors", 0),
            action_execution_errors=errors.get("action_execution_errors", 0),
            llm_errors=errors.get("llm_errors", 0),
            vision_errors=errors.get("vision_errors", 0),
            error_rate=errors.get("error_rate", 0.0),

            # Complexity
            avg_cards_in_hand=complexity.get("avg_cards_in_hand", 0.0),
            avg_minions_on_board=complexity.get("avg_minions_on_board", 0.0),
            avg_enemy_minions=complexity.get("avg_enemy_minions", 0.0),
            avg_playable_cards=complexity.get("avg_playable_cards", 0.0),
            max_board_complexity=complexity.get("max_board_complexity", 0),
            decision_points=complexity.get("decision_points", 0),

            raw_experiment_metrics=data,
        )

        return result

    def _merge_experiment_metrics(self, result: GameResult, data: Dict):
        """Merge experiment metrics data into an existing GameResult."""
        exp_info = data.get("experiment_info", {})
        llm_usage = data.get("llm_usage", {})
        timing = data.get("timing", {})
        errors = data.get("errors", {})
        complexity = data.get("game_complexity", {})
        actions = data.get("action_distribution", {})
        action_pcts = data.get("action_percentages", {})

        # Update experiment info
        result.experiment_name = exp_info.get("experiment_name", result.experiment_name)
        result.experiment_type = exp_info.get("experiment_type", result.experiment_type)
        result.llm_model = exp_info.get("llm_model", result.llm_model)

        # Update actions
        result.actions = actions
        result.action_percentages = action_pcts

        # Update LLM usage
        result.total_tokens = llm_usage.get("total_tokens", result.total_tokens)
        result.prompt_tokens = llm_usage.get("total_prompt_tokens", result.prompt_tokens)
        result.completion_tokens = llm_usage.get("total_completion_tokens", result.completion_tokens)
        result.num_llm_calls = llm_usage.get("num_calls", result.num_llm_calls)
        result.avg_tokens_per_call = llm_usage.get("avg_tokens_per_call", result.avg_tokens_per_call)
        result.llm_calls_per_module = llm_usage.get("calls_per_module", result.llm_calls_per_module)
        result.tokens_per_module = llm_usage.get("tokens_per_module", result.tokens_per_module)

        # Update timing
        result.total_decision_time = timing.get("total_decision_time", result.total_decision_time)
        result.avg_decision_time = timing.get("avg_decision_time", result.avg_decision_time)
        result.min_decision_time = timing.get("min_decision_time", result.min_decision_time)
        result.max_decision_time = timing.get("max_decision_time", result.max_decision_time)
        result.module_avg_times = timing.get("module_avg_times", result.module_avg_times)

        # Update errors
        result.total_errors = errors.get("total_errors", result.total_errors)
        result.action_parse_errors = errors.get("action_parse_errors", result.action_parse_errors)
        result.action_execution_errors = errors.get("action_execution_errors", result.action_execution_errors)
        result.llm_errors = errors.get("llm_errors", result.llm_errors)
        result.vision_errors = errors.get("vision_errors", result.vision_errors)
        result.error_rate = errors.get("error_rate", result.error_rate)

        # Update complexity
        result.avg_cards_in_hand = complexity.get("avg_cards_in_hand", result.avg_cards_in_hand)
        result.avg_minions_on_board = complexity.get("avg_minions_on_board", result.avg_minions_on_board)
        result.avg_enemy_minions = complexity.get("avg_enemy_minions", result.avg_enemy_minions)
        result.avg_playable_cards = complexity.get("avg_playable_cards", result.avg_playable_cards)
        result.max_board_complexity = complexity.get("max_board_complexity", result.max_board_complexity)
        result.decision_points = complexity.get("decision_points", result.decision_points)

        result.raw_experiment_metrics = data

    def load_all_results(self, specific_path: Optional[str] = None) -> List[GameResult]:
        """Load all results from all runs or a specific path."""
        all_results = []

        if specific_path:
            path = Path(specific_path)
            if path.exists():
                results = self.load_run(path)
                all_results.extend(results)
        else:
            runs = self.discovery.find_all_runs()
            print(f"Found {len(runs)} run directories")

            for run_path in runs:
                print(f"  Loading: {run_path}")
                results = self.load_run(run_path)
                all_results.extend(results)

        print(f"Loaded {len(all_results)} game results total")
        return all_results


class StatisticsCalculator:
    """Calculate statistics from game results."""

    @staticmethod
    def group_by_experiment(results: List[GameResult]) -> Dict[str, List[GameResult]]:
        """Group results by experiment name."""
        groups = defaultdict(list)
        for result in results:
            key = result.experiment_name or f"run_{Path(result.run_path).name}"
            groups[key].append(result)
        return dict(groups)

    @staticmethod
    def group_by_model(results: List[GameResult]) -> Dict[str, List[GameResult]]:
        """Group results by LLM model."""
        groups = defaultdict(list)
        for result in results:
            key = result.llm_model or "unknown"
            groups[key].append(result)
        return dict(groups)

    @staticmethod
    def calculate_win_rate(results: List[GameResult]) -> float:
        """Calculate win rate for a set of results."""
        if not results:
            return 0.0
        wins = sum(1 for r in results if r.outcome == "win")
        return wins / len(results) * 100

    @staticmethod
    def calculate_summary_stats(results: List[GameResult]) -> Dict[str, Any]:
        """Calculate comprehensive summary statistics for a set of results."""
        if not results:
            return {}

        wins = sum(1 for r in results if r.outcome == "win")
        losses = sum(1 for r in results if r.outcome == "loss")

        # Game outcome stats
        turns = [r.total_turns for r in results if r.total_turns > 0]
        durations = [r.duration_seconds for r in results if r.duration_seconds > 0]

        # LLM stats
        tokens = [r.total_tokens for r in results if r.total_tokens > 0]
        llm_calls = [r.num_llm_calls for r in results if r.num_llm_calls > 0]

        # Timing stats
        decision_times = [r.avg_decision_time for r in results if r.avg_decision_time > 0]
        total_decision_times = [r.total_decision_time for r in results if r.total_decision_time > 0]

        # Efficiency stats
        mana_effs = [r.avg_mana_efficiency for r in results if r.avg_mana_efficiency > 0]
        attack_effs = [r.avg_attack_efficiency for r in results if r.avg_attack_efficiency > 0]
        damages = [r.total_damage_dealt for r in results]
        cards = [r.total_cards_played for r in results]

        # Error stats
        errors = [r.total_errors for r in results]

        # Complexity stats
        complexities = [r.max_board_complexity for r in results if r.max_board_complexity > 0]
        decision_points = [r.decision_points for r in results if r.decision_points > 0]

        # Vision stats
        vision_sessions = [r.num_vision_sessions for r in results]
        screenshots = [r.num_screenshots_processed for r in results]

        return {
            # Basic counts
            "num_games": len(results),
            "wins": wins,
            "losses": losses,
            "win_rate": wins / len(results) * 100 if results else 0,

            # Game stats
            "avg_turns": np.mean(turns) if turns else 0,
            "std_turns": np.std(turns) if turns else 0,
            "min_turns": min(turns) if turns else 0,
            "max_turns": max(turns) if turns else 0,

            "avg_duration": np.mean(durations) if durations else 0,
            "std_duration": np.std(durations) if durations else 0,
            "total_duration": sum(durations),

            # LLM usage
            "avg_tokens": np.mean(tokens) if tokens else 0,
            "std_tokens": np.std(tokens) if tokens else 0,
            "total_tokens": sum(tokens),
            "avg_llm_calls": np.mean(llm_calls) if llm_calls else 0,
            "total_llm_calls": sum(llm_calls),

            # Timing
            "avg_decision_time": np.mean(decision_times) if decision_times else 0,
            "std_decision_time": np.std(decision_times) if decision_times else 0,
            "total_decision_time": sum(total_decision_times),

            # Efficiency
            "avg_mana_efficiency": np.mean(mana_effs) if mana_effs else 0,
            "avg_attack_efficiency": np.mean(attack_effs) if attack_effs else 0,
            "avg_damage_per_game": np.mean(damages) if damages else 0,
            "total_damage": sum(damages),
            "avg_cards_per_game": np.mean(cards) if cards else 0,
            "total_cards": sum(cards),

            # Errors
            "avg_errors": np.mean(errors) if errors else 0,
            "total_errors": sum(errors),

            # Complexity
            "avg_complexity": np.mean(complexities) if complexities else 0,
            "avg_decision_points": np.mean(decision_points) if decision_points else 0,

            # Vision
            "avg_vision_sessions": np.mean(vision_sessions) if vision_sessions else 0,
            "total_vision_sessions": sum(vision_sessions),
            "avg_screenshots": np.mean(screenshots) if screenshots else 0,
            "total_screenshots": sum(screenshots),
        }

    @staticmethod
    def calculate_action_distribution(results: List[GameResult]) -> Dict[str, float]:
        """Calculate aggregate action distribution across results."""
        if not results:
            return {}

        action_totals = defaultdict(int)
        total_actions = 0

        for result in results:
            for action, count in result.actions.items():
                if action != "total":
                    action_totals[action] += count
                    total_actions += count

        if total_actions == 0:
            return {}

        return {action: count / total_actions * 100
                for action, count in action_totals.items()}

    @staticmethod
    def calculate_turn_by_turn_stats(results: List[GameResult]) -> Dict[int, Dict[str, float]]:
        """Calculate turn-by-turn statistics across games."""
        turn_data = defaultdict(lambda: {
            "mana_efficiency": [],
            "cards_played": [],
            "damage_dealt": [],
            "decision_cycles": [],
            "duration": [],
        })

        for result in results:
            for turn in result.turns:
                tn = turn.turn_number
                turn_data[tn]["mana_efficiency"].append(turn.mana_efficiency_percent)
                turn_data[tn]["cards_played"].append(turn.cards_played)
                turn_data[tn]["damage_dealt"].append(turn.damage_dealt)
                turn_data[tn]["decision_cycles"].append(turn.decision_cycles)
                turn_data[tn]["duration"].append(turn.duration_seconds)

        # Calculate averages
        turn_stats = {}
        for turn_num, data in sorted(turn_data.items()):
            turn_stats[turn_num] = {
                "avg_mana_efficiency": np.mean(data["mana_efficiency"]) if data["mana_efficiency"] else 0,
                "avg_cards_played": np.mean(data["cards_played"]) if data["cards_played"] else 0,
                "avg_damage_dealt": np.mean(data["damage_dealt"]) if data["damage_dealt"] else 0,
                "avg_decision_cycles": np.mean(data["decision_cycles"]) if data["decision_cycles"] else 0,
                "avg_duration": np.mean(data["duration"]) if data["duration"] else 0,
                "num_games": len(data["mana_efficiency"]),
            }

        return turn_stats


class ResultsVisualizer:
    """Generate visualizations from game results."""

    def __init__(self, output_dir: str = "analysis_output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Set style
        try:
            plt.style.use('seaborn-v0_8-whitegrid')
        except:
            plt.style.use('seaborn-whitegrid')
        self.colors = plt.cm.Set2.colors

    def plot_win_rates(self, stats_by_group: Dict[str, Dict],
                       title: str = "Win Rates by Experiment") -> Path:
        """Create a bar chart of win rates."""
        groups = list(stats_by_group.keys())
        win_rates = [stats_by_group[g].get('win_rate', 0) for g in groups]
        num_games = [stats_by_group[g].get('num_games', 0) for g in groups]

        fig, ax = plt.subplots(figsize=(12, 6))

        bars = ax.bar(range(len(groups)), win_rates, color=self.colors[:len(groups)])

        for i, (bar, rate, n) in enumerate(zip(bars, win_rates, num_games)):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                   f'{rate:.1f}%\n(n={n})', ha='center', va='bottom', fontsize=9)

        ax.set_xlabel('Experiment', fontsize=12)
        ax.set_ylabel('Win Rate (%)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(groups, rotation=45, ha='right')
        ax.set_ylim(0, 110)

        plt.tight_layout()
        output_path = self.output_dir / "win_rates.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        return output_path

    def plot_efficiency_comparison(self, stats_by_group: Dict[str, Dict],
                                    title: str = "Efficiency Metrics") -> Path:
        """Create a multi-bar chart comparing efficiency metrics."""
        groups = list(stats_by_group.keys())

        metrics = {
            "Mana Efficiency (%)": [stats_by_group[g].get('avg_mana_efficiency', 0) for g in groups],
            "Attack Efficiency (%)": [stats_by_group[g].get('avg_attack_efficiency', 0) for g in groups],
        }

        x = np.arange(len(groups))
        width = 0.35

        fig, ax = plt.subplots(figsize=(12, 6))

        for i, (metric_name, values) in enumerate(metrics.items()):
            offset = width * (i - len(metrics)/2 + 0.5)
            bars = ax.bar(x + offset, values, width, label=metric_name, color=self.colors[i])

            for bar, val in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                       f'{val:.1f}', ha='center', va='bottom', fontsize=8)

        ax.set_xlabel('Experiment', fontsize=12)
        ax.set_ylabel('Percentage (%)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(groups, rotation=45, ha='right')
        ax.legend()
        ax.set_ylim(0, 110)

        plt.tight_layout()
        output_path = self.output_dir / "efficiency_comparison.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        return output_path

    def plot_token_usage(self, stats_by_group: Dict[str, Dict],
                         title: str = "Token Usage by Experiment") -> Path:
        """Create a bar chart of token usage."""
        groups = list(stats_by_group.keys())
        avg_tokens = [stats_by_group[g].get('avg_tokens', 0) for g in groups]
        std_tokens = [stats_by_group[g].get('std_tokens', 0) for g in groups]

        fig, ax = plt.subplots(figsize=(12, 6))

        bars = ax.bar(range(len(groups)), avg_tokens,
                     yerr=std_tokens, capsize=5,
                     color=self.colors[:len(groups)])

        for bar, tokens in zip(bars, avg_tokens):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
                   f'{tokens:,.0f}', ha='center', va='bottom', fontsize=9)

        ax.set_xlabel('Experiment', fontsize=12)
        ax.set_ylabel('Average Tokens per Game', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(groups, rotation=45, ha='right')

        plt.tight_layout()
        output_path = self.output_dir / "token_usage.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        return output_path

    def plot_decision_times(self, stats_by_group: Dict[str, Dict],
                            title: str = "Decision Times by Experiment") -> Path:
        """Create a bar chart of decision times."""
        groups = list(stats_by_group.keys())
        avg_times = [stats_by_group[g].get('avg_decision_time', 0) for g in groups]
        std_times = [stats_by_group[g].get('std_decision_time', 0) for g in groups]

        fig, ax = plt.subplots(figsize=(12, 6))

        bars = ax.bar(range(len(groups)), avg_times,
                     yerr=std_times, capsize=5,
                     color=self.colors[:len(groups)])

        for bar, time in zip(bars, avg_times):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                   f'{time:.2f}s', ha='center', va='bottom', fontsize=9)

        ax.set_xlabel('Experiment', fontsize=12)
        ax.set_ylabel('Average Decision Time (seconds)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(groups, rotation=45, ha='right')

        plt.tight_layout()
        output_path = self.output_dir / "decision_times.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        return output_path

    def plot_action_distribution(self, results_by_group: Dict[str, List[GameResult]],
                                  title: str = "Action Distribution") -> Path:
        """Create a stacked bar chart of action distributions."""
        calc = StatisticsCalculator()

        groups = list(results_by_group.keys())
        action_dists = {g: calc.calculate_action_distribution(results)
                       for g, results in results_by_group.items()}

        all_actions = set()
        for dist in action_dists.values():
            all_actions.update(dist.keys())
        all_actions = sorted(all_actions)

        if not all_actions:
            print("No action data available for plotting")
            return None

        fig, ax = plt.subplots(figsize=(14, 8))

        x = np.arange(len(groups))
        width = 0.8
        bottom = np.zeros(len(groups))

        for i, action in enumerate(all_actions):
            values = [action_dists[g].get(action, 0) for g in groups]
            bars = ax.bar(x, values, width, label=action, bottom=bottom,
                         color=self.colors[i % len(self.colors)])
            bottom += values

        ax.set_xlabel('Experiment', fontsize=12)
        ax.set_ylabel('Action Distribution (%)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(groups, rotation=45, ha='right')
        ax.legend(loc='upper right', bbox_to_anchor=(1.15, 1))

        plt.tight_layout()
        output_path = self.output_dir / "action_distribution.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        return output_path

    def plot_turn_progression(self, results: List[GameResult],
                               title: str = "Turn-by-Turn Progression") -> Path:
        """Plot how metrics change across turns."""
        calc = StatisticsCalculator()
        turn_stats = calc.calculate_turn_by_turn_stats(results)

        if not turn_stats:
            print("No turn data available for plotting")
            return None

        turns = sorted(turn_stats.keys())

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Mana efficiency
        ax1 = axes[0, 0]
        values = [turn_stats[t]['avg_mana_efficiency'] for t in turns]
        ax1.plot(turns, values, marker='o', color=self.colors[0])
        ax1.fill_between(turns, values, alpha=0.3, color=self.colors[0])
        ax1.set_xlabel('Turn')
        ax1.set_ylabel('Mana Efficiency (%)')
        ax1.set_title('Mana Efficiency by Turn')

        # Cards played
        ax2 = axes[0, 1]
        values = [turn_stats[t]['avg_cards_played'] for t in turns]
        ax2.plot(turns, values, marker='o', color=self.colors[1])
        ax2.fill_between(turns, values, alpha=0.3, color=self.colors[1])
        ax2.set_xlabel('Turn')
        ax2.set_ylabel('Cards Played')
        ax2.set_title('Cards Played by Turn')

        # Damage dealt
        ax3 = axes[1, 0]
        values = [turn_stats[t]['avg_damage_dealt'] for t in turns]
        ax3.plot(turns, values, marker='o', color=self.colors[2])
        ax3.fill_between(turns, values, alpha=0.3, color=self.colors[2])
        ax3.set_xlabel('Turn')
        ax3.set_ylabel('Damage Dealt')
        ax3.set_title('Damage Dealt by Turn')

        # Turn duration
        ax4 = axes[1, 1]
        values = [turn_stats[t]['avg_duration'] for t in turns]
        ax4.plot(turns, values, marker='o', color=self.colors[3])
        ax4.fill_between(turns, values, alpha=0.3, color=self.colors[3])
        ax4.set_xlabel('Turn')
        ax4.set_ylabel('Duration (seconds)')
        ax4.set_title('Turn Duration by Turn')

        fig.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()

        output_path = self.output_dir / "turn_progression.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        return output_path

    def plot_comparison_dashboard(self, stats_by_group: Dict[str, Dict],
                                   title: str = "Experiment Comparison Dashboard") -> Path:
        """Create a comprehensive comparison dashboard."""
        groups = list(stats_by_group.keys())

        fig = plt.figure(figsize=(16, 12))
        gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)

        # 1. Win Rate
        ax1 = fig.add_subplot(gs[0, 0])
        win_rates = [stats_by_group[g].get('win_rate', 0) for g in groups]
        bars = ax1.bar(range(len(groups)), win_rates, color=self.colors[:len(groups)])
        ax1.set_title('Win Rate (%)', fontweight='bold')
        ax1.set_xticks(range(len(groups)))
        ax1.set_xticklabels(groups, rotation=45, ha='right', fontsize=8)
        ax1.set_ylim(0, 110)

        # 2. Average Turns
        ax2 = fig.add_subplot(gs[0, 1])
        avg_turns = [stats_by_group[g].get('avg_turns', 0) for g in groups]
        bars = ax2.bar(range(len(groups)), avg_turns, color=self.colors[:len(groups)])
        ax2.set_title('Average Turns per Game', fontweight='bold')
        ax2.set_xticks(range(len(groups)))
        ax2.set_xticklabels(groups, rotation=45, ha='right', fontsize=8)

        # 3. Token Usage
        ax3 = fig.add_subplot(gs[0, 2])
        avg_tokens = [stats_by_group[g].get('avg_tokens', 0) / 1000 for g in groups]
        bars = ax3.bar(range(len(groups)), avg_tokens, color=self.colors[:len(groups)])
        ax3.set_title('Average Tokens (K)', fontweight='bold')
        ax3.set_xticks(range(len(groups)))
        ax3.set_xticklabels(groups, rotation=45, ha='right', fontsize=8)

        # 4. Decision Time
        ax4 = fig.add_subplot(gs[1, 0])
        avg_times = [stats_by_group[g].get('avg_decision_time', 0) for g in groups]
        bars = ax4.bar(range(len(groups)), avg_times, color=self.colors[:len(groups)])
        ax4.set_title('Avg Decision Time (s)', fontweight='bold')
        ax4.set_xticks(range(len(groups)))
        ax4.set_xticklabels(groups, rotation=45, ha='right', fontsize=8)

        # 5. Mana Efficiency
        ax5 = fig.add_subplot(gs[1, 1])
        mana_effs = [stats_by_group[g].get('avg_mana_efficiency', 0) for g in groups]
        bars = ax5.bar(range(len(groups)), mana_effs, color=self.colors[:len(groups)])
        ax5.set_title('Mana Efficiency (%)', fontweight='bold')
        ax5.set_xticks(range(len(groups)))
        ax5.set_xticklabels(groups, rotation=45, ha='right', fontsize=8)

        # 6. Error Rate
        ax6 = fig.add_subplot(gs[1, 2])
        avg_errors = [stats_by_group[g].get('avg_errors', 0) for g in groups]
        bars = ax6.bar(range(len(groups)), avg_errors, color=self.colors[:len(groups)])
        ax6.set_title('Average Errors per Game', fontweight='bold')
        ax6.set_xticks(range(len(groups)))
        ax6.set_xticklabels(groups, rotation=45, ha='right', fontsize=8)

        fig.suptitle(title, fontsize=16, fontweight='bold', y=1.02)

        output_path = self.output_dir / "comparison_dashboard.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        return output_path

    def plot_error_breakdown(self, results_by_group: Dict[str, List[GameResult]],
                              title: str = "Error Breakdown") -> Path:
        """Create a stacked bar chart of error types."""
        groups = list(results_by_group.keys())

        error_types = {
            "Action Parse": [],
            "Action Execution": [],
            "LLM Errors": [],
            "Vision Errors": [],
        }

        for group in groups:
            results = results_by_group[group]
            error_types["Action Parse"].append(sum(r.action_parse_errors for r in results))
            error_types["Action Execution"].append(sum(r.action_execution_errors for r in results))
            error_types["LLM Errors"].append(sum(r.llm_errors for r in results))
            error_types["Vision Errors"].append(sum(r.vision_errors for r in results))

        fig, ax = plt.subplots(figsize=(12, 6))

        x = np.arange(len(groups))
        width = 0.8
        bottom = np.zeros(len(groups))

        for i, (error_type, values) in enumerate(error_types.items()):
            bars = ax.bar(x, values, width, label=error_type, bottom=bottom,
                         color=self.colors[i % len(self.colors)])
            bottom += np.array(values)

        ax.set_xlabel('Experiment', fontsize=12)
        ax.set_ylabel('Total Errors', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(groups, rotation=45, ha='right')
        ax.legend()

        plt.tight_layout()
        output_path = self.output_dir / "error_breakdown.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        return output_path


class ReportGenerator:
    """Generate text reports from game results."""

    def __init__(self, output_dir: str = "analysis_output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_summary_report(self, stats_by_group: Dict[str, Dict],
                                 results_by_group: Dict[str, List[GameResult]]) -> Path:
        """Generate a comprehensive text summary report."""
        lines = []
        lines.append("=" * 80)
        lines.append("HEARTHSTONE AGENT EXPERIMENT RESULTS REPORT")
        lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("=" * 80)
        lines.append("")

        # Overall summary
        total_games = sum(stats.get('num_games', 0) for stats in stats_by_group.values())
        total_wins = sum(stats.get('wins', 0) for stats in stats_by_group.values())
        total_tokens = sum(stats.get('total_tokens', 0) for stats in stats_by_group.values())
        total_errors = sum(stats.get('total_errors', 0) for stats in stats_by_group.values())

        lines.append("OVERALL SUMMARY")
        lines.append("-" * 40)
        lines.append(f"Total Experiments: {len(stats_by_group)}")
        lines.append(f"Total Games: {total_games}")
        lines.append(f"Total Wins: {total_wins}")
        lines.append(f"Overall Win Rate: {total_wins/total_games*100:.1f}%" if total_games > 0 else "N/A")
        lines.append(f"Total Tokens Used: {total_tokens:,}")
        lines.append(f"Total Errors: {total_errors}")
        lines.append("")

        # Per-experiment details
        for exp_name, stats in sorted(stats_by_group.items()):
            lines.append("")
            lines.append("=" * 80)
            lines.append(f"EXPERIMENT: {exp_name}")
            lines.append("=" * 80)

            # Get sample result for metadata
            sample_results = results_by_group.get(exp_name, [])
            if sample_results:
                lines.append(f"LLM Model: {sample_results[0].llm_model}")
                lines.append(f"Experiment Type: {sample_results[0].experiment_type}")

            lines.append("")
            lines.append("PERFORMANCE METRICS")
            lines.append("-" * 40)
            lines.append(f"  Games Played: {stats.get('num_games', 0)}")
            lines.append(f"  Wins: {stats.get('wins', 0)}")
            lines.append(f"  Losses: {stats.get('losses', 0)}")
            lines.append(f"  Win Rate: {stats.get('win_rate', 0):.1f}%")

            lines.append("")
            lines.append("GAME STATISTICS")
            lines.append("-" * 40)
            lines.append(f"  Avg Turns: {stats.get('avg_turns', 0):.1f} +/- {stats.get('std_turns', 0):.1f}")
            lines.append(f"  Turn Range: {stats.get('min_turns', 0)} - {stats.get('max_turns', 0)}")
            lines.append(f"  Avg Duration: {stats.get('avg_duration', 0):.1f}s +/- {stats.get('std_duration', 0):.1f}s")
            lines.append(f"  Total Play Time: {stats.get('total_duration', 0)/60:.1f} minutes")

            lines.append("")
            lines.append("EFFICIENCY METRICS")
            lines.append("-" * 40)
            lines.append(f"  Avg Mana Efficiency: {stats.get('avg_mana_efficiency', 0):.1f}%")
            lines.append(f"  Avg Attack Efficiency: {stats.get('avg_attack_efficiency', 0):.1f}%")
            lines.append(f"  Avg Damage/Game: {stats.get('avg_damage_per_game', 0):.1f}")
            lines.append(f"  Avg Cards/Game: {stats.get('avg_cards_per_game', 0):.1f}")

            lines.append("")
            lines.append("LLM USAGE")
            lines.append("-" * 40)
            lines.append(f"  Avg Tokens/Game: {stats.get('avg_tokens', 0):,.0f}")
            lines.append(f"  Total Tokens: {stats.get('total_tokens', 0):,}")
            lines.append(f"  Avg LLM Calls/Game: {stats.get('avg_llm_calls', 0):.0f}")
            lines.append(f"  Total LLM Calls: {stats.get('total_llm_calls', 0)}")

            lines.append("")
            lines.append("TIMING")
            lines.append("-" * 40)
            lines.append(f"  Avg Decision Time: {stats.get('avg_decision_time', 0):.2f}s")
            lines.append(f"  Decision Time Std: {stats.get('std_decision_time', 0):.2f}s")
            lines.append(f"  Total Decision Time: {stats.get('total_decision_time', 0):.1f}s")

            lines.append("")
            lines.append("ERRORS")
            lines.append("-" * 40)
            lines.append(f"  Avg Errors/Game: {stats.get('avg_errors', 0):.1f}")
            lines.append(f"  Total Errors: {stats.get('total_errors', 0)}")

            lines.append("")
            lines.append("VISION PROCESSING")
            lines.append("-" * 40)
            lines.append(f"  Avg Vision Sessions/Game: {stats.get('avg_vision_sessions', 0):.0f}")
            lines.append(f"  Total Vision Sessions: {stats.get('total_vision_sessions', 0)}")
            lines.append(f"  Total Screenshots: {stats.get('total_screenshots', 0)}")

        # Rankings
        lines.append("")
        lines.append("=" * 80)
        lines.append("RANKINGS")
        lines.append("=" * 80)

        # Win rate ranking
        lines.append("")
        lines.append("Win Rate Ranking:")
        sorted_by_wr = sorted(stats_by_group.items(),
                             key=lambda x: x[1].get('win_rate', 0), reverse=True)
        for i, (exp, stats) in enumerate(sorted_by_wr, 1):
            lines.append(f"  {i}. {exp}: {stats.get('win_rate', 0):.1f}%")

        # Token efficiency ranking
        lines.append("")
        lines.append("Token Efficiency Ranking (Win Rate per 1K Tokens):")
        efficiencies = []
        for exp, stats in stats_by_group.items():
            wr = stats.get('win_rate', 0)
            tokens = stats.get('avg_tokens', 1)
            eff = wr / (tokens / 1000) if tokens > 0 else 0
            efficiencies.append((exp, eff))
        sorted_by_eff = sorted(efficiencies, key=lambda x: x[1], reverse=True)
        for i, (exp, eff) in enumerate(sorted_by_eff, 1):
            lines.append(f"  {i}. {exp}: {eff:.2f}")

        # Speed ranking
        lines.append("")
        lines.append("Speed Ranking (Fastest Avg Decision Time):")
        sorted_by_time = sorted(stats_by_group.items(),
                               key=lambda x: x[1].get('avg_decision_time', float('inf')))
        for i, (exp, stats) in enumerate(sorted_by_time, 1):
            lines.append(f"  {i}. {exp}: {stats.get('avg_decision_time', 0):.2f}s")

        # Mana efficiency ranking
        lines.append("")
        lines.append("Mana Efficiency Ranking:")
        sorted_by_mana = sorted(stats_by_group.items(),
                               key=lambda x: x[1].get('avg_mana_efficiency', 0), reverse=True)
        for i, (exp, stats) in enumerate(sorted_by_mana, 1):
            lines.append(f"  {i}. {exp}: {stats.get('avg_mana_efficiency', 0):.1f}%")

        lines.append("")
        lines.append("=" * 80)
        lines.append("END OF REPORT")
        lines.append("=" * 80)

        report_content = "\n".join(lines)

        output_path = self.output_dir / "summary_report.txt"
        with open(output_path, 'w') as f:
            f.write(report_content)

        return output_path

    def generate_csv_report(self, results: List[GameResult]) -> Path:
        """Generate a CSV report with all game data."""
        if not PANDAS_AVAILABLE:
            print("pandas not available, skipping CSV generation")
            return None

        rows = []
        for r in results:
            rows.append({
                "game_id": r.game_id,
                "experiment_name": r.experiment_name,
                "experiment_type": r.experiment_type,
                "llm_model": r.llm_model,
                "outcome": r.outcome,
                "total_turns": r.total_turns,
                "duration_seconds": r.duration_seconds,
                "final_player_health": r.final_player_health,
                "final_opponent_health": r.final_opponent_health,
                "avg_mana_efficiency": r.avg_mana_efficiency,
                "avg_attack_efficiency": r.avg_attack_efficiency,
                "total_damage_dealt": r.total_damage_dealt,
                "total_cards_played": r.total_cards_played,
                "total_tokens": r.total_tokens,
                "num_llm_calls": r.num_llm_calls,
                "avg_decision_time": r.avg_decision_time,
                "total_errors": r.total_errors,
                "num_vision_sessions": r.num_vision_sessions,
                "num_checkpoints": r.num_checkpoints,
            })

        df = pd.DataFrame(rows)

        output_path = self.output_dir / "game_results.csv"
        df.to_csv(output_path, index=False)

        return output_path

    def generate_turn_csv(self, results: List[GameResult]) -> Path:
        """Generate a CSV with turn-by-turn data."""
        if not PANDAS_AVAILABLE:
            print("pandas not available, skipping turn CSV generation")
            return None

        rows = []
        for r in results:
            for turn in r.turns:
                rows.append({
                    "game_id": r.game_id,
                    "experiment_name": r.experiment_name,
                    "llm_model": r.llm_model,
                    "turn_number": turn.turn_number,
                    "duration_seconds": turn.duration_seconds,
                    "mana_available": turn.mana_available,
                    "mana_spent": turn.mana_spent,
                    "mana_efficiency_percent": turn.mana_efficiency_percent,
                    "cards_played": turn.cards_played,
                    "damage_dealt": turn.damage_dealt,
                    "decision_cycles": turn.decision_cycles,
                    "player_health_start": turn.player_health_start,
                    "player_health_end": turn.player_health_end,
                    "opponent_health_start": turn.opponent_health_start,
                    "opponent_health_end": turn.opponent_health_end,
                    "strategic_mode": turn.strategic_mode,
                })

        if not rows:
            print("No turn data available for CSV")
            return None

        df = pd.DataFrame(rows)

        output_path = self.output_dir / "turn_data.csv"
        df.to_csv(output_path, index=False)

        return output_path


def main():
    parser = argparse.ArgumentParser(description="Analyze Hearthstone agent experiment results")
    parser.add_argument("--runs-dir", type=str, default="runs",
                       help="Directory containing experiment runs")
    parser.add_argument("--run-path", type=str, default=None,
                       help="Specific run directory to analyze")
    parser.add_argument("--output-dir", type=str, default="analysis_output",
                       help="Directory for output files")
    parser.add_argument("--no-plots", action="store_true",
                       help="Skip generating plots")
    parser.add_argument("--no-report", action="store_true",
                       help="Skip generating text report")
    parser.add_argument("--group-by", type=str, default="experiment",
                       choices=["experiment", "model"],
                       help="How to group results for comparison")

    args = parser.parse_args()

    print("=" * 60)
    print("HEARTHSTONE AGENT RESULTS ANALYZER")
    print("=" * 60)
    print()

    # Load results
    print("Loading experiment results...")
    loader = ResultsLoader(args.runs_dir)
    results = loader.load_all_results(args.run_path)

    if not results:
        print("No experiment results found!")
        print(f"Looked in: {args.runs_dir}")
        if args.run_path:
            print(f"Specific path: {args.run_path}")
        print("\nExpected directory structure:")
        print("  runs/")
        print("    <run_directory>/")
        print("      metrics/game_metrics_*.json")
        print("      experiment_metrics/exp_*.json")
        print("      checkpoints/checkpoint_*.json")
        print("      hearthstone_analysis/cropped_regions/session_*/")
        return

    # Group and calculate statistics
    print("\nCalculating statistics...")
    calc = StatisticsCalculator()

    if args.group_by == "model":
        results_by_group = calc.group_by_model(results)
    else:
        results_by_group = calc.group_by_experiment(results)

    stats_by_group = {group: calc.calculate_summary_stats(group_results)
                      for group, group_results in results_by_group.items()}

    # Print quick summary
    print("\n" + "-" * 40)
    print("QUICK SUMMARY")
    print("-" * 40)
    for group_name, stats in sorted(stats_by_group.items()):
        print(f"{group_name}:")
        print(f"  Games: {stats.get('num_games', 0)}, "
              f"Win Rate: {stats.get('win_rate', 0):.1f}%, "
              f"Avg Tokens: {stats.get('avg_tokens', 0):,.0f}, "
              f"Mana Eff: {stats.get('avg_mana_efficiency', 0):.1f}%")
    print("-" * 40)

    # Generate plots
    if not args.no_plots:
        print("\nGenerating visualizations...")
        viz = ResultsVisualizer(args.output_dir)

        plots = [
            ("Win rates", lambda: viz.plot_win_rates(stats_by_group)),
            ("Efficiency comparison", lambda: viz.plot_efficiency_comparison(stats_by_group)),
            ("Token usage", lambda: viz.plot_token_usage(stats_by_group)),
            ("Decision times", lambda: viz.plot_decision_times(stats_by_group)),
            ("Action distribution", lambda: viz.plot_action_distribution(results_by_group)),
            ("Turn progression", lambda: viz.plot_turn_progression(results)),
            ("Comparison dashboard", lambda: viz.plot_comparison_dashboard(stats_by_group)),
            ("Error breakdown", lambda: viz.plot_error_breakdown(results_by_group)),
        ]

        for name, plot_func in plots:
            try:
                plot_path = plot_func()
                if plot_path:
                    print(f"  - {name} chart: {plot_path}")
            except Exception as e:
                print(f"  - Error generating {name} chart: {e}")

    # Generate reports
    if not args.no_report:
        print("\nGenerating reports...")
        reporter = ReportGenerator(args.output_dir)

        try:
            report_path = reporter.generate_summary_report(stats_by_group, results_by_group)
            print(f"  - Summary report: {report_path}")
        except Exception as e:
            print(f"  - Error generating summary report: {e}")

        try:
            csv_path = reporter.generate_csv_report(results)
            if csv_path:
                print(f"  - Game results CSV: {csv_path}")
        except Exception as e:
            print(f"  - Error generating CSV report: {e}")

        try:
            turn_csv_path = reporter.generate_turn_csv(results)
            if turn_csv_path:
                print(f"  - Turn data CSV: {turn_csv_path}")
        except Exception as e:
            print(f"  - Error generating turn CSV: {e}")

    print("\n" + "=" * 60)
    print("Analysis complete!")
    print(f"Output directory: {args.output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
