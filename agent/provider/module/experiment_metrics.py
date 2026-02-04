"""
Enhanced Experiment Metrics Tracking for Hearthstone Agent

Tracks additional data points specific to experimental comparisons:
- Action distribution (play_card, attack, end_turn frequencies)
- Decision time per action
- LLM token usage
- Game state complexity metrics
- Error rates and failure modes
- Experiment-specific annotations
"""

import os
import json
import time
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime
from collections import defaultdict

from agent.log import Logger
from agent.config import Config

logger = Logger()
config = Config()


@dataclass
class ActionDistribution:
    """Tracks distribution of action types"""
    play_card: int = 0
    attack_face: int = 0
    attack_trade: int = 0
    hero_power: int = 0
    end_turn: int = 0
    hover_card: int = 0
    view_state: int = 0
    other: int = 0

    def total(self) -> int:
        return (self.play_card + self.attack_face + self.attack_trade +
                self.hero_power + self.end_turn + self.hover_card +
                self.view_state + self.other)

    def to_dict(self) -> Dict[str, int]:
        return {
            "play_card": self.play_card,
            "attack_face": self.attack_face,
            "attack_trade": self.attack_trade,
            "hero_power": self.hero_power,
            "end_turn": self.end_turn,
            "hover_card": self.hover_card,
            "view_state": self.view_state,
            "other": self.other,
            "total": self.total()
        }

    def percentages(self) -> Dict[str, float]:
        total = self.total()
        if total == 0:
            return {k: 0.0 for k in self.to_dict().keys()}
        d = self.to_dict()
        return {k: (v / total) * 100 for k, v in d.items() if k != "total"}


@dataclass
class LLMUsageMetrics:
    """Tracks LLM token usage"""
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    num_calls: int = 0
    calls_per_module: Dict[str, int] = field(default_factory=dict)
    tokens_per_module: Dict[str, int] = field(default_factory=dict)

    def add_call(self, module: str, prompt_tokens: int, completion_tokens: int):
        self.total_prompt_tokens += prompt_tokens
        self.total_completion_tokens += completion_tokens
        self.total_tokens += prompt_tokens + completion_tokens
        self.num_calls += 1

        if module not in self.calls_per_module:
            self.calls_per_module[module] = 0
            self.tokens_per_module[module] = 0

        self.calls_per_module[module] += 1
        self.tokens_per_module[module] += prompt_tokens + completion_tokens

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_tokens,
            "num_calls": self.num_calls,
            "avg_tokens_per_call": self.total_tokens / max(1, self.num_calls),
            "calls_per_module": self.calls_per_module,
            "tokens_per_module": self.tokens_per_module,
        }


@dataclass
class ErrorMetrics:
    """Tracks errors and failures"""
    total_errors: int = 0
    action_parse_errors: int = 0
    action_execution_errors: int = 0
    llm_errors: int = 0
    vision_errors: int = 0
    timeout_errors: int = 0
    error_messages: List[str] = field(default_factory=list)

    def add_error(self, error_type: str, message: str = ""):
        self.total_errors += 1
        if error_type == "action_parse":
            self.action_parse_errors += 1
        elif error_type == "action_execution":
            self.action_execution_errors += 1
        elif error_type == "llm":
            self.llm_errors += 1
        elif error_type == "vision":
            self.vision_errors += 1
        elif error_type == "timeout":
            self.timeout_errors += 1

        if message:
            self.error_messages.append(f"[{error_type}] {message}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_errors": self.total_errors,
            "action_parse_errors": self.action_parse_errors,
            "action_execution_errors": self.action_execution_errors,
            "llm_errors": self.llm_errors,
            "vision_errors": self.vision_errors,
            "timeout_errors": self.timeout_errors,
            "error_rate": self.total_errors / max(1, self.total_errors + 1),  # Placeholder
            "recent_errors": self.error_messages[-10:],  # Last 10 errors
        }


@dataclass
class GameStateComplexity:
    """Tracks game state complexity over time"""
    avg_cards_in_hand: float = 0.0
    avg_minions_on_board: float = 0.0
    avg_enemy_minions: float = 0.0
    avg_playable_cards: float = 0.0
    max_board_complexity: int = 0  # Total minions on board at peak
    decision_points: int = 0  # Number of non-trivial decisions

    # Running totals for averaging
    _total_cards: int = 0
    _total_minions: int = 0
    _total_enemy: int = 0
    _total_playable: int = 0
    _samples: int = 0

    def add_sample(self, cards_in_hand: int, friendly_minions: int,
                   enemy_minions: int, playable_cards: int):
        self._total_cards += cards_in_hand
        self._total_minions += friendly_minions
        self._total_enemy += enemy_minions
        self._total_playable += playable_cards
        self._samples += 1

        total_board = friendly_minions + enemy_minions
        if total_board > self.max_board_complexity:
            self.max_board_complexity = total_board

        # Count as decision point if multiple options available
        if playable_cards > 1 or friendly_minions > 0:
            self.decision_points += 1

        # Update averages
        if self._samples > 0:
            self.avg_cards_in_hand = self._total_cards / self._samples
            self.avg_minions_on_board = self._total_minions / self._samples
            self.avg_enemy_minions = self._total_enemy / self._samples
            self.avg_playable_cards = self._total_playable / self._samples

    def to_dict(self) -> Dict[str, Any]:
        return {
            "avg_cards_in_hand": round(self.avg_cards_in_hand, 2),
            "avg_minions_on_board": round(self.avg_minions_on_board, 2),
            "avg_enemy_minions": round(self.avg_enemy_minions, 2),
            "avg_playable_cards": round(self.avg_playable_cards, 2),
            "max_board_complexity": self.max_board_complexity,
            "decision_points": self.decision_points,
            "samples": self._samples,
        }


@dataclass
class DecisionTimingMetrics:
    """Tracks timing of decisions"""
    total_decision_time: float = 0.0
    decision_times: List[float] = field(default_factory=list)
    module_times: Dict[str, List[float]] = field(default_factory=lambda: defaultdict(list))

    def add_decision(self, duration: float, module: str = "action_planning"):
        self.decision_times.append(duration)
        self.total_decision_time += duration
        self.module_times[module].append(duration)

    def to_dict(self) -> Dict[str, Any]:
        avg_time = sum(self.decision_times) / max(1, len(self.decision_times))
        module_avgs = {
            k: sum(v) / max(1, len(v))
            for k, v in self.module_times.items()
        }
        return {
            "total_decision_time": round(self.total_decision_time, 2),
            "num_decisions": len(self.decision_times),
            "avg_decision_time": round(avg_time, 3),
            "min_decision_time": round(min(self.decision_times), 3) if self.decision_times else 0,
            "max_decision_time": round(max(self.decision_times), 3) if self.decision_times else 0,
            "module_avg_times": {k: round(v, 3) for k, v in module_avgs.items()},
        }


@dataclass
class ExperimentGameMetrics:
    """Complete metrics for a single game in an experiment"""
    # Experiment info
    experiment_name: str = ""
    experiment_type: str = ""
    llm_model: str = ""
    game_id: str = ""
    start_time: float = 0.0
    end_time: float = 0.0

    # Game outcome
    outcome: str = "unknown"
    total_turns: int = 0
    final_player_health: int = 0
    final_opponent_health: int = 0

    # Detailed metrics
    action_distribution: ActionDistribution = field(default_factory=ActionDistribution)
    llm_usage: LLMUsageMetrics = field(default_factory=LLMUsageMetrics)
    errors: ErrorMetrics = field(default_factory=ErrorMetrics)
    complexity: GameStateComplexity = field(default_factory=GameStateComplexity)
    timing: DecisionTimingMetrics = field(default_factory=DecisionTimingMetrics)

    # Efficiency metrics
    total_mana_spent: int = 0
    total_mana_available: int = 0
    total_damage_dealt: int = 0
    total_cards_played: int = 0
    total_attacks_made: int = 0

    def to_dict(self) -> Dict[str, Any]:
        duration = self.end_time - self.start_time if self.end_time > 0 else 0
        mana_efficiency = (self.total_mana_spent / max(1, self.total_mana_available)) * 100

        return {
            "experiment_info": {
                "experiment_name": self.experiment_name,
                "experiment_type": self.experiment_type,
                "llm_model": self.llm_model,
                "game_id": self.game_id,
            },
            "game_summary": {
                "outcome": self.outcome,
                "duration_seconds": round(duration, 2),
                "total_turns": self.total_turns,
                "final_player_health": self.final_player_health,
                "final_opponent_health": self.final_opponent_health,
            },
            "efficiency": {
                "mana_efficiency_percent": round(mana_efficiency, 1),
                "total_mana_spent": self.total_mana_spent,
                "total_mana_available": self.total_mana_available,
                "total_damage_dealt": self.total_damage_dealt,
                "avg_damage_per_turn": round(self.total_damage_dealt / max(1, self.total_turns), 2),
                "total_cards_played": self.total_cards_played,
                "avg_cards_per_turn": round(self.total_cards_played / max(1, self.total_turns), 2),
                "total_attacks_made": self.total_attacks_made,
            },
            "action_distribution": self.action_distribution.to_dict(),
            "action_percentages": self.action_distribution.percentages(),
            "llm_usage": self.llm_usage.to_dict(),
            "errors": self.errors.to_dict(),
            "game_complexity": self.complexity.to_dict(),
            "timing": self.timing.to_dict(),
        }


class ExperimentMetricsTracker:
    """
    Main tracker for experiment metrics.
    Singleton pattern for consistent tracking across the pipeline.
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        self._initialized = True
        self.current_game: Optional[ExperimentGameMetrics] = None
        self.all_games: List[ExperimentGameMetrics] = []

        # Current decision tracking
        self._decision_start_time: float = 0.0
        self._current_module: str = ""

        # Output directory
        self.metrics_dir = os.path.join(config.work_dir, 'experiment_metrics')
        os.makedirs(self.metrics_dir, exist_ok=True)

        logger.info(f"ExperimentMetricsTracker initialized. Output: {self.metrics_dir}")

    def reset(self):
        """Reset for new experiment run."""
        self._initialized = False
        self.__init__()

    def start_game(self, experiment_name: str, experiment_type: str, llm_model: str):
        """Start tracking a new game."""
        game_id = datetime.now().strftime("%Y%m%d_%H%M%S")

        self.current_game = ExperimentGameMetrics(
            experiment_name=experiment_name,
            experiment_type=experiment_type,
            llm_model=llm_model,
            game_id=game_id,
            start_time=time.time(),
        )

        logger.info(f"[EXP_METRICS] Game started: {experiment_name} ({experiment_type})")

    def end_game(self, outcome: str, player_health: int, opponent_health: int, turns: int):
        """End the current game and save metrics."""
        if not self.current_game:
            return

        self.current_game.end_time = time.time()
        self.current_game.outcome = outcome
        self.current_game.final_player_health = player_health
        self.current_game.final_opponent_health = opponent_health
        self.current_game.total_turns = turns

        # Save to all games
        self.all_games.append(self.current_game)

        # Save to file
        self._save_game_metrics()
        self._print_experiment_summary()

    def record_action(self, action_type: str):
        """Record an action taken."""
        if not self.current_game:
            return

        dist = self.current_game.action_distribution
        if action_type == "play_card":
            dist.play_card += 1
            self.current_game.total_cards_played += 1
        elif action_type == "attack_face":
            dist.attack_face += 1
            self.current_game.total_attacks_made += 1
        elif action_type == "attack_trade":
            dist.attack_trade += 1
            self.current_game.total_attacks_made += 1
        elif action_type == "hero_power":
            dist.hero_power += 1
        elif action_type == "end_turn":
            dist.end_turn += 1
        elif action_type == "hover_card":
            dist.hover_card += 1
        elif action_type == "view_state":
            dist.view_state += 1
        else:
            dist.other += 1

    def record_llm_call(self, module: str, prompt_tokens: int, completion_tokens: int):
        """Record an LLM API call."""
        if not self.current_game:
            return

        self.current_game.llm_usage.add_call(module, prompt_tokens, completion_tokens)

    def record_error(self, error_type: str, message: str = ""):
        """Record an error."""
        if not self.current_game:
            return

        self.current_game.errors.add_error(error_type, message)

    def record_game_state(self, cards: int, friendly_minions: int,
                          enemy_minions: int, playable_cards: int):
        """Record game state complexity."""
        if not self.current_game:
            return

        self.current_game.complexity.add_sample(
            cards, friendly_minions, enemy_minions, playable_cards
        )

    def start_decision(self, module: str = "action_planning"):
        """Start timing a decision."""
        self._decision_start_time = time.time()
        self._current_module = module

    def end_decision(self):
        """End timing a decision."""
        if self._decision_start_time > 0 and self.current_game:
            duration = time.time() - self._decision_start_time
            self.current_game.timing.add_decision(duration, self._current_module)
            self._decision_start_time = 0.0

    def add_mana(self, spent: int, available: int):
        """Record mana usage."""
        if self.current_game:
            self.current_game.total_mana_spent += spent
            self.current_game.total_mana_available += available

    def add_damage(self, damage: int):
        """Record damage dealt."""
        if self.current_game:
            self.current_game.total_damage_dealt += damage

    def _save_game_metrics(self):
        """Save current game metrics to file."""
        if not self.current_game:
            return

        filename = f"exp_{self.current_game.experiment_name}_{self.current_game.game_id}.json"
        filepath = os.path.join(self.metrics_dir, filename)

        with open(filepath, 'w') as f:
            json.dump(self.current_game.to_dict(), f, indent=2)

        logger.info(f"[EXP_METRICS] Saved to: {filepath}")

    def _print_experiment_summary(self):
        """Print experiment summary."""
        if not self.current_game:
            return

        g = self.current_game
        d = g.to_dict()

        summary = f"""
╔══════════════════════════════════════════════════════════════════════╗
║                    EXPERIMENT METRICS SUMMARY                         ║
╠══════════════════════════════════════════════════════════════════════╣
║  Experiment: {g.experiment_name:<55} ║
║  Type: {g.experiment_type:<61} ║
║  LLM: {g.llm_model:<62} ║
║  Game ID: {g.game_id:<58} ║
╠══════════════════════════════════════════════════════════════════════╣
║  OUTCOME: {g.outcome:<58} ║
║  Duration: {d['game_summary']['duration_seconds']} seconds{' ' * (48 - len(str(d['game_summary']['duration_seconds'])))}║
║  Turns: {g.total_turns:<60} ║
║  Final Health: Player {g.final_player_health} / Opponent {g.final_opponent_health}{' ' * (35 - len(str(g.final_player_health)) - len(str(g.final_opponent_health)))}║
╠══════════════════════════════════════════════════════════════════════╣
║  ACTION DISTRIBUTION                                                  ║
║  ─────────────────                                                    ║
║  Play Card: {g.action_distribution.play_card} ({d['action_percentages'].get('play_card', 0):.1f}%){' ' * (48 - len(str(g.action_distribution.play_card)))}║
║  Attack Face: {g.action_distribution.attack_face} ({d['action_percentages'].get('attack_face', 0):.1f}%){' ' * (46 - len(str(g.action_distribution.attack_face)))}║
║  Attack Trade: {g.action_distribution.attack_trade} ({d['action_percentages'].get('attack_trade', 0):.1f}%){' ' * (45 - len(str(g.action_distribution.attack_trade)))}║
║  End Turn: {g.action_distribution.end_turn} ({d['action_percentages'].get('end_turn', 0):.1f}%){' ' * (49 - len(str(g.action_distribution.end_turn)))}║
║  Total Actions: {g.action_distribution.total():<52} ║
╠══════════════════════════════════════════════════════════════════════╣
║  LLM USAGE                                                            ║
║  ─────────                                                            ║
║  Total Tokens: {g.llm_usage.total_tokens:<54} ║
║  API Calls: {g.llm_usage.num_calls:<57} ║
║  Avg Tokens/Call: {d['llm_usage']['avg_tokens_per_call']:.1f}{' ' * (49 - len(f"{d['llm_usage']['avg_tokens_per_call']:.1f}"))}║
╠══════════════════════════════════════════════════════════════════════╣
║  TIMING                                                               ║
║  ──────                                                               ║
║  Avg Decision Time: {d['timing']['avg_decision_time']:.3f}s{' ' * (46 - len(f"{d['timing']['avg_decision_time']:.3f}"))}║
║  Total Decision Time: {d['timing']['total_decision_time']:.1f}s{' ' * (44 - len(f"{d['timing']['total_decision_time']:.1f}"))}║
╠══════════════════════════════════════════════════════════════════════╣
║  ERRORS                                                               ║
║  ──────                                                               ║
║  Total Errors: {g.errors.total_errors:<54} ║
╚══════════════════════════════════════════════════════════════════════╝
"""
        logger.write(summary)

    def get_experiment_comparison(self) -> Dict[str, Any]:
        """Get comparison data across all games in this experiment run."""
        if not self.all_games:
            return {}

        wins = sum(1 for g in self.all_games if g.outcome == "win")
        losses = sum(1 for g in self.all_games if g.outcome == "loss")

        return {
            "total_games": len(self.all_games),
            "wins": wins,
            "losses": losses,
            "win_rate": wins / max(1, len(self.all_games)) * 100,
            "avg_turns": sum(g.total_turns for g in self.all_games) / max(1, len(self.all_games)),
            "avg_damage": sum(g.total_damage_dealt for g in self.all_games) / max(1, len(self.all_games)),
            "total_tokens_used": sum(g.llm_usage.total_tokens for g in self.all_games),
            "total_errors": sum(g.errors.total_errors for g in self.all_games),
        }
