"""
Performance metrics tracking for the Hearthstone agent.
Tracks game-level, turn-level, and decision cycle-level statistics.
"""

import os
import json
import time
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field, asdict
from datetime import datetime

from agent.log import Logger
from agent.config import Config

logger = Logger()
config = Config()


@dataclass
class DecisionCycleMetrics:
    """Metrics for a single decision cycle within a turn."""
    cycle_number: int
    start_time: float
    end_time: float = 0.0
    duration_seconds: float = 0.0
    action_taken: str = ""
    action_type: str = ""  # play_card, attack, end_turn, etc.
    was_successful: bool = True

    def complete(self, action: str, action_type: str, success: bool = True):
        self.end_time = time.time()
        self.duration_seconds = self.end_time - self.start_time
        self.action_taken = action
        self.action_type = action_type
        self.was_successful = success


@dataclass
class TurnMetrics:
    """Metrics for a single turn."""
    turn_number: int
    start_time: float
    end_time: float = 0.0
    duration_seconds: float = 0.0

    # Mana efficiency
    mana_available: int = 0
    mana_spent: int = 0
    mana_wasted: int = 0
    mana_efficiency_percent: float = 0.0

    # Attack efficiency
    minions_that_could_attack: int = 0
    minions_that_attacked: int = 0
    potential_damage: int = 0
    damage_dealt: int = 0
    attack_efficiency_percent: float = 0.0

    # Cards
    cards_in_hand_start: int = 0
    playable_cards: int = 0
    cards_played: int = 0

    # Decision cycles
    decision_cycles: List[DecisionCycleMetrics] = field(default_factory=list)
    total_decision_cycles: int = 0

    # Health tracking
    player_health_start: int = 30
    player_health_end: int = 30
    opponent_health_start: int = 30
    opponent_health_end: int = 30

    # Strategic info
    strategic_mode: str = "BALANCED"

    def complete(self):
        self.end_time = time.time()
        self.duration_seconds = self.end_time - self.start_time
        self.total_decision_cycles = len(self.decision_cycles)

        # Calculate mana efficiency
        if self.mana_available > 0:
            self.mana_wasted = self.mana_available - self.mana_spent
            self.mana_efficiency_percent = (self.mana_spent / self.mana_available) * 100

        # Calculate attack efficiency
        if self.minions_that_could_attack > 0:
            self.attack_efficiency_percent = (self.minions_that_attacked / self.minions_that_could_attack) * 100


@dataclass
class GameMetrics:
    """Metrics for an entire game."""
    game_id: str
    start_time: float
    end_time: float = 0.0
    duration_seconds: float = 0.0

    # Game outcome
    outcome: str = "unknown"  # win, loss, draw, timeout, unknown
    total_turns: int = 0

    # Turn data
    turns: List[TurnMetrics] = field(default_factory=list)

    # Aggregated stats
    avg_turn_duration_seconds: float = 0.0
    avg_decision_cycles_per_turn: float = 0.0
    avg_mana_efficiency_percent: float = 0.0
    avg_attack_efficiency_percent: float = 0.0
    avg_cards_played_per_turn: float = 0.0
    avg_damage_per_turn: float = 0.0

    total_mana_spent: int = 0
    total_mana_wasted: int = 0
    total_cards_played: int = 0
    total_damage_dealt: int = 0
    total_decision_cycles: int = 0

    # Player stats
    final_player_health: int = 0
    final_opponent_health: int = 0

    def complete(self, outcome: str = "unknown"):
        self.end_time = time.time()
        self.duration_seconds = self.end_time - self.start_time
        self.outcome = outcome
        self.total_turns = len(self.turns)

        if self.total_turns > 0:
            # Calculate aggregates
            total_duration = sum(t.duration_seconds for t in self.turns)
            self.avg_turn_duration_seconds = total_duration / self.total_turns

            total_cycles = sum(t.total_decision_cycles for t in self.turns)
            self.total_decision_cycles = total_cycles
            self.avg_decision_cycles_per_turn = total_cycles / self.total_turns

            mana_efficiencies = [t.mana_efficiency_percent for t in self.turns if t.mana_available > 0]
            if mana_efficiencies:
                self.avg_mana_efficiency_percent = sum(mana_efficiencies) / len(mana_efficiencies)

            attack_efficiencies = [t.attack_efficiency_percent for t in self.turns if t.minions_that_could_attack > 0]
            if attack_efficiencies:
                self.avg_attack_efficiency_percent = sum(attack_efficiencies) / len(attack_efficiencies)

            self.total_cards_played = sum(t.cards_played for t in self.turns)
            self.avg_cards_played_per_turn = self.total_cards_played / self.total_turns

            self.total_damage_dealt = sum(t.damage_dealt for t in self.turns)
            self.avg_damage_per_turn = self.total_damage_dealt / self.total_turns

            self.total_mana_spent = sum(t.mana_spent for t in self.turns)
            self.total_mana_wasted = sum(t.mana_wasted for t in self.turns)

            # Get final health from last turn
            if self.turns:
                last_turn = self.turns[-1]
                self.final_player_health = last_turn.player_health_end
                self.final_opponent_health = last_turn.opponent_health_end


class PerformanceMetrics:
    """
    Main class for tracking and managing performance metrics.
    Singleton pattern to ensure consistent tracking across the pipeline.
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
        self.current_game: Optional[GameMetrics] = None
        self.current_turn: Optional[TurnMetrics] = None
        self.current_cycle: Optional[DecisionCycleMetrics] = None

        # Output directory
        self.metrics_dir = os.path.join(config.work_dir, 'metrics')
        os.makedirs(self.metrics_dir, exist_ok=True)

        logger.info(f"PerformanceMetrics initialized. Output directory: {self.metrics_dir}")

    def reset(self):
        """Reset for a new game."""
        self._initialized = False
        self.__init__()

    # ==================== GAME LEVEL ====================

    def start_game(self) -> GameMetrics:
        """Start tracking a new game."""
        game_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.current_game = GameMetrics(
            game_id=game_id,
            start_time=time.time()
        )
        logger.info(f"[METRICS] Game started: {game_id}")
        return self.current_game

    def end_game(self, outcome: str = "unknown"):
        """End the current game and calculate final metrics."""
        if not self.current_game:
            logger.warn("[METRICS] No game to end")
            return

        # Complete any ongoing turn
        if self.current_turn:
            self.end_turn()

        self.current_game.complete(outcome)

        # Save metrics
        self._save_game_metrics()
        self._print_game_summary()

        logger.info(f"[METRICS] Game ended: {outcome}")

    # ==================== TURN LEVEL ====================

    def start_turn(self, turn_number: int) -> TurnMetrics:
        """Start tracking a new turn."""
        # Complete previous turn if exists
        if self.current_turn:
            self.end_turn()

        self.current_turn = TurnMetrics(
            turn_number=turn_number,
            start_time=time.time()
        )

        if self.current_game:
            self.current_game.turns.append(self.current_turn)

        logger.debug(f"[METRICS] Turn {turn_number} started")
        return self.current_turn

    def end_turn(self):
        """End the current turn."""
        if not self.current_turn:
            return

        # Complete any ongoing cycle
        if self.current_cycle:
            self.end_decision_cycle("end_turn", "end_turn")

        self.current_turn.complete()
        logger.debug(f"[METRICS] Turn {self.current_turn.turn_number} ended - Duration: {self.current_turn.duration_seconds:.2f}s, Cycles: {self.current_turn.total_decision_cycles}")

        self.current_turn = None

    def update_turn_mana(self, available: int, spent: int = 0):
        """Update mana information for current turn."""
        if self.current_turn:
            self.current_turn.mana_available = available
            if spent > 0:
                self.current_turn.mana_spent = spent

    def add_mana_spent(self, amount: int):
        """Add to mana spent this turn."""
        if self.current_turn:
            self.current_turn.mana_spent += amount

    def update_turn_attacks(self, could_attack: int, did_attack: int = 0, potential_damage: int = 0, actual_damage: int = 0):
        """Update attack information for current turn."""
        if self.current_turn:
            self.current_turn.minions_that_could_attack = could_attack
            self.current_turn.minions_that_attacked = did_attack
            self.current_turn.potential_damage = potential_damage
            self.current_turn.damage_dealt = actual_damage

    def add_attack(self, damage: int = 0):
        """Record an attack action."""
        if self.current_turn:
            self.current_turn.minions_that_attacked += 1
            self.current_turn.damage_dealt += damage

    def update_turn_cards(self, in_hand: int, playable: int, played: int = 0):
        """Update card information for current turn."""
        if self.current_turn:
            self.current_turn.cards_in_hand_start = in_hand
            self.current_turn.playable_cards = playable
            if played > 0:
                self.current_turn.cards_played = played

    def add_card_played(self):
        """Record a card being played."""
        if self.current_turn:
            self.current_turn.cards_played += 1

    def update_turn_health(self, player_health: int, opponent_health: int, is_start: bool = True):
        """Update health values."""
        if self.current_turn:
            if is_start:
                self.current_turn.player_health_start = player_health
                self.current_turn.opponent_health_start = opponent_health
            else:
                self.current_turn.player_health_end = player_health
                self.current_turn.opponent_health_end = opponent_health

    def update_turn_strategy(self, mode: str):
        """Update strategic mode for current turn."""
        if self.current_turn:
            self.current_turn.strategic_mode = mode

    # ==================== DECISION CYCLE LEVEL ====================

    def start_decision_cycle(self) -> DecisionCycleMetrics:
        """Start a new decision cycle within the current turn."""
        cycle_number = len(self.current_turn.decision_cycles) + 1 if self.current_turn else 1

        self.current_cycle = DecisionCycleMetrics(
            cycle_number=cycle_number,
            start_time=time.time()
        )

        if self.current_turn:
            self.current_turn.decision_cycles.append(self.current_cycle)

        return self.current_cycle

    def end_decision_cycle(self, action: str, action_type: str, success: bool = True):
        """End the current decision cycle."""
        if self.current_cycle:
            self.current_cycle.complete(action, action_type, success)
            logger.debug(f"[METRICS] Decision cycle {self.current_cycle.cycle_number} - Action: {action_type}, Duration: {self.current_cycle.duration_seconds:.2f}s")
            self.current_cycle = None

    # ==================== UTILITY METHODS ====================

    def detect_game_outcome(self, player_health: int, opponent_health: int) -> Optional[str]:
        """Attempt to detect game outcome based on health values."""
        if player_health <= 0:
            return "loss"
        elif opponent_health <= 0:
            return "win"
        return None

    def _save_game_metrics(self):
        """Save game metrics to a JSON file."""
        if not self.current_game:
            return

        filename = f"game_metrics_{self.current_game.game_id}.json"
        filepath = os.path.join(self.metrics_dir, filename)

        # Convert to dict for JSON serialization
        def convert_to_dict(obj):
            if hasattr(obj, '__dataclass_fields__'):
                result = {}
                for field_name in obj.__dataclass_fields__:
                    value = getattr(obj, field_name)
                    if isinstance(value, list):
                        result[field_name] = [convert_to_dict(item) for item in value]
                    else:
                        result[field_name] = value
                return result
            return obj

        metrics_dict = convert_to_dict(self.current_game)

        with open(filepath, 'w') as f:
            json.dump(metrics_dict, f, indent=2)

        logger.info(f"[METRICS] Game metrics saved to: {filepath}")

    def _print_game_summary(self):
        """Print a summary of the game metrics."""
        if not self.current_game:
            return

        g = self.current_game

        summary = f"""
╔══════════════════════════════════════════════════════════════════╗
║                    GAME PERFORMANCE SUMMARY                       ║
╠══════════════════════════════════════════════════════════════════╣
║  Game ID: {g.game_id:<54} ║
║  Outcome: {g.outcome:<54} ║
║  Duration: {g.duration_seconds:.1f} seconds{' ' * (46 - len(f'{g.duration_seconds:.1f}'))}║
╠══════════════════════════════════════════════════════════════════╣
║  TURN STATISTICS                                                  ║
║  ─────────────────                                                ║
║  Total Turns: {g.total_turns:<51} ║
║  Avg Turn Duration: {g.avg_turn_duration_seconds:.2f}s{' ' * (43 - len(f'{g.avg_turn_duration_seconds:.2f}'))}║
║  Avg Decision Cycles/Turn: {g.avg_decision_cycles_per_turn:.1f}{' ' * (36 - len(f'{g.avg_decision_cycles_per_turn:.1f}'))}║
║  Total Decision Cycles: {g.total_decision_cycles:<39} ║
╠══════════════════════════════════════════════════════════════════╣
║  RESOURCE EFFICIENCY                                              ║
║  ───────────────────                                              ║
║  Avg Mana Efficiency: {g.avg_mana_efficiency_percent:.1f}%{' ' * (40 - len(f'{g.avg_mana_efficiency_percent:.1f}'))}║
║  Total Mana Spent: {g.total_mana_spent:<45} ║
║  Total Mana Wasted: {g.total_mana_wasted:<44} ║
║  Avg Attack Efficiency: {g.avg_attack_efficiency_percent:.1f}%{' ' * (38 - len(f'{g.avg_attack_efficiency_percent:.1f}'))}║
╠══════════════════════════════════════════════════════════════════╣
║  CARD & DAMAGE STATISTICS                                         ║
║  ────────────────────────                                         ║
║  Total Cards Played: {g.total_cards_played:<43} ║
║  Avg Cards/Turn: {g.avg_cards_played_per_turn:.1f}{' ' * (47 - len(f'{g.avg_cards_played_per_turn:.1f}'))}║
║  Total Damage Dealt: {g.total_damage_dealt:<43} ║
║  Avg Damage/Turn: {g.avg_damage_per_turn:.1f}{' ' * (46 - len(f'{g.avg_damage_per_turn:.1f}'))}║
╠══════════════════════════════════════════════════════════════════╣
║  FINAL STATE                                                      ║
║  ───────────                                                      ║
║  Player Health: {g.final_player_health:<48} ║
║  Opponent Health: {g.final_opponent_health:<46} ║
╚══════════════════════════════════════════════════════════════════╝
"""
        logger.write(summary)

        # Also print per-turn breakdown
        if g.turns:
            logger.write("\n[METRICS] Per-Turn Breakdown:")
            logger.write("-" * 100)
            logger.write(f"{'Turn':<6} {'Duration':<10} {'Cycles':<8} {'Mana Eff':<10} {'Attack Eff':<12} {'Cards':<7} {'Damage':<8} {'Strategy':<12}")
            logger.write("-" * 100)

            for t in g.turns:
                logger.write(
                    f"{t.turn_number:<6} "
                    f"{t.duration_seconds:.1f}s{' ' * (7 - len(f'{t.duration_seconds:.1f}'))} "
                    f"{t.total_decision_cycles:<8} "
                    f"{t.mana_efficiency_percent:.0f}%{' ' * (8 - len(f'{t.mana_efficiency_percent:.0f}'))} "
                    f"{t.attack_efficiency_percent:.0f}%{' ' * (10 - len(f'{t.attack_efficiency_percent:.0f}'))} "
                    f"{t.cards_played:<7} "
                    f"{t.damage_dealt:<8} "
                    f"{t.strategic_mode:<12}"
                )
            logger.write("-" * 100)

    def get_current_metrics(self) -> Dict[str, Any]:
        """Get current metrics as a dictionary."""
        result = {
            "game": None,
            "current_turn": None,
            "current_cycle": None
        }

        if self.current_game:
            result["game"] = {
                "game_id": self.current_game.game_id,
                "turns_completed": len(self.current_game.turns),
                "duration_so_far": time.time() - self.current_game.start_time
            }

        if self.current_turn:
            result["current_turn"] = {
                "turn_number": self.current_turn.turn_number,
                "decision_cycles": len(self.current_turn.decision_cycles),
                "cards_played": self.current_turn.cards_played,
                "mana_spent": self.current_turn.mana_spent
            }

        return result
