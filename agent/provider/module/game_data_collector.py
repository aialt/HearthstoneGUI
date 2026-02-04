"""
Comprehensive Game Data Collector for Hearthstone Agent

Collects detailed per-action and per-turn data including:
- Card plays with mana costs and card details
- Attacks with minion attack values and targets
- Board state snapshots
- Mana tracking (available, spent, efficiency)
- Damage tracking (actual damage per attack)
- Decision timing and reasoning
- Strategic mode and decisions
- LLM token usage per action
"""

import os
import json
import time
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field, asdict
from datetime import datetime
from collections import defaultdict

from agent.log import Logger
from agent.config import Config

logger = Logger()
config = Config()


@dataclass
class CardInfo:
    """Information about a card."""
    index: int
    name: str = ""
    card_type: str = ""  # Minion, Spell, Weapon
    mana_cost: int = 0
    attack: int = 0  # For minions/weapons
    health: int = 0  # For minions
    card_text: str = ""
    rarity: str = ""
    is_playable: bool = False

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class MinionInfo:
    """Information about a minion on the board."""
    index: int
    attack: int = 0
    health: int = 0
    can_attack: bool = False
    has_taunt: bool = False
    is_frozen: bool = False
    is_divine_shield: bool = False

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class BoardState:
    """Snapshot of the board state at a point in time."""
    timestamp: float
    turn_number: int

    # Health
    player_health: int = 30
    player_armor: int = 0
    opponent_health: int = 30
    opponent_armor: int = 0

    # Mana
    current_mana: int = 0
    max_mana: int = 0

    # Cards
    cards_in_hand: int = 0
    playable_cards: List[int] = field(default_factory=list)

    # Board
    friendly_minions: List[MinionInfo] = field(default_factory=list)
    enemy_minions: List[MinionInfo] = field(default_factory=list)
    attackable_minions: List[int] = field(default_factory=list)

    # Flags
    can_use_hero_power: bool = False
    hero_power_cost: int = 2

    def to_dict(self) -> Dict:
        result = {
            "timestamp": self.timestamp,
            "turn_number": self.turn_number,
            "player_health": self.player_health,
            "player_armor": self.player_armor,
            "opponent_health": self.opponent_health,
            "opponent_armor": self.opponent_armor,
            "current_mana": self.current_mana,
            "max_mana": self.max_mana,
            "cards_in_hand": self.cards_in_hand,
            "playable_cards": self.playable_cards,
            "friendly_minions": [m.to_dict() for m in self.friendly_minions],
            "enemy_minions": [m.to_dict() for m in self.enemy_minions],
            "attackable_minions": self.attackable_minions,
            "can_use_hero_power": self.can_use_hero_power,
            "hero_power_cost": self.hero_power_cost,
        }
        return result


@dataclass
class ActionRecord:
    """Record of a single action taken."""
    timestamp: float
    turn_number: int
    action_number: int  # Action number within the turn

    # Action info
    action_type: str  # play_card, attack_face, attack_trade, hero_power, end_turn
    action_string: str  # Raw action string
    success: bool = True

    # Card play details (if action_type == play_card)
    card_played: Optional[CardInfo] = None
    card_index: int = -1
    mana_cost: int = 0
    target_type: str = ""  # board, enemy_hero, enemy_minion, friendly_minion

    # Attack details (if action_type in [attack_face, attack_trade])
    attacker_index: int = -1
    attacker_attack: int = 0
    target_index: int = -1
    target_type_attack: str = ""  # face, minion
    damage_dealt: int = 0

    # Timing
    decision_time_seconds: float = 0.0
    execution_time_seconds: float = 0.0

    # LLM info
    llm_tokens_used: int = 0
    llm_reasoning: str = ""

    # Board state before action
    board_state_before: Optional[BoardState] = None

    def to_dict(self) -> Dict:
        result = {
            "timestamp": self.timestamp,
            "turn_number": self.turn_number,
            "action_number": self.action_number,
            "action_type": self.action_type,
            "action_string": self.action_string,
            "success": self.success,
            "card_index": self.card_index,
            "mana_cost": self.mana_cost,
            "target_type": self.target_type,
            "attacker_index": self.attacker_index,
            "attacker_attack": self.attacker_attack,
            "target_index": self.target_index,
            "target_type_attack": self.target_type_attack,
            "damage_dealt": self.damage_dealt,
            "decision_time_seconds": self.decision_time_seconds,
            "execution_time_seconds": self.execution_time_seconds,
            "llm_tokens_used": self.llm_tokens_used,
            "llm_reasoning": self.llm_reasoning[:500] if self.llm_reasoning else "",
        }
        if self.card_played:
            result["card_played"] = self.card_played.to_dict()
        if self.board_state_before:
            result["board_state_before"] = self.board_state_before.to_dict()
        return result


@dataclass
class TurnRecord:
    """Record of a complete turn."""
    turn_number: int
    start_time: float
    end_time: float = 0.0
    duration_seconds: float = 0.0

    # Starting state
    starting_mana: int = 0
    starting_hand_size: int = 0
    starting_player_health: int = 30
    starting_opponent_health: int = 30
    starting_friendly_minions: int = 0
    starting_enemy_minions: int = 0

    # Ending state
    ending_mana: int = 0
    ending_hand_size: int = 0
    ending_player_health: int = 30
    ending_opponent_health: int = 30
    ending_friendly_minions: int = 0
    ending_enemy_minions: int = 0

    # Actions
    actions: List[ActionRecord] = field(default_factory=list)
    total_actions: int = 0

    # Mana usage
    mana_available: int = 0
    mana_spent: int = 0
    mana_wasted: int = 0
    mana_efficiency_percent: float = 0.0

    # Cards
    cards_drawn: int = 0
    cards_played: int = 0
    cards_played_details: List[Dict] = field(default_factory=list)

    # Combat
    attacks_made: int = 0
    attack_details: List[Dict] = field(default_factory=list)
    total_damage_dealt: int = 0
    damage_to_face: int = 0
    damage_to_minions: int = 0

    # Minions
    minions_played: int = 0
    minions_killed: int = 0
    friendly_minions_lost: int = 0

    # Strategic
    strategic_mode: str = "BALANCED"
    strategic_reasoning: str = ""

    # Timing
    total_decision_time: float = 0.0
    avg_decision_time: float = 0.0

    # Errors
    errors: List[str] = field(default_factory=list)

    def complete(self):
        """Calculate final metrics for the turn."""
        self.end_time = time.time()
        self.duration_seconds = self.end_time - self.start_time
        self.total_actions = len(self.actions)

        # Calculate mana
        self.mana_wasted = self.mana_available - self.mana_spent
        if self.mana_available > 0:
            self.mana_efficiency_percent = (self.mana_spent / self.mana_available) * 100

        # Calculate averages
        if self.actions:
            self.total_decision_time = sum(a.decision_time_seconds for a in self.actions)
            self.avg_decision_time = self.total_decision_time / len(self.actions)

    def to_dict(self) -> Dict:
        return {
            "turn_number": self.turn_number,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_seconds": self.duration_seconds,
            "starting_state": {
                "mana": self.starting_mana,
                "hand_size": self.starting_hand_size,
                "player_health": self.starting_player_health,
                "opponent_health": self.starting_opponent_health,
                "friendly_minions": self.starting_friendly_minions,
                "enemy_minions": self.starting_enemy_minions,
            },
            "ending_state": {
                "mana": self.ending_mana,
                "hand_size": self.ending_hand_size,
                "player_health": self.ending_player_health,
                "opponent_health": self.ending_opponent_health,
                "friendly_minions": self.ending_friendly_minions,
                "enemy_minions": self.ending_enemy_minions,
            },
            "actions": [a.to_dict() for a in self.actions],
            "total_actions": self.total_actions,
            "mana": {
                "available": self.mana_available,
                "spent": self.mana_spent,
                "wasted": self.mana_wasted,
                "efficiency_percent": round(self.mana_efficiency_percent, 1),
            },
            "cards": {
                "drawn": self.cards_drawn,
                "played": self.cards_played,
                "played_details": self.cards_played_details,
            },
            "combat": {
                "attacks_made": self.attacks_made,
                "attack_details": self.attack_details,
                "total_damage_dealt": self.total_damage_dealt,
                "damage_to_face": self.damage_to_face,
                "damage_to_minions": self.damage_to_minions,
            },
            "minions": {
                "played": self.minions_played,
                "killed": self.minions_killed,
                "friendly_lost": self.friendly_minions_lost,
            },
            "strategy": {
                "mode": self.strategic_mode,
                "reasoning": self.strategic_reasoning[:200] if self.strategic_reasoning else "",
            },
            "timing": {
                "total_decision_time": round(self.total_decision_time, 3),
                "avg_decision_time": round(self.avg_decision_time, 3),
            },
            "errors": self.errors,
        }


@dataclass
class GameRecord:
    """Complete record of a game."""
    game_id: str
    start_time: float
    end_time: float = 0.0
    duration_seconds: float = 0.0

    # Experiment info
    experiment_name: str = ""
    experiment_type: str = ""
    llm_model: str = ""

    # Game outcome
    outcome: str = "unknown"  # win, loss, draw, timeout
    final_player_health: int = 0
    final_opponent_health: int = 0

    # Turns
    turns: List[TurnRecord] = field(default_factory=list)
    total_turns: int = 0

    # Aggregated stats
    total_mana_spent: int = 0
    total_mana_available: int = 0
    total_mana_wasted: int = 0
    overall_mana_efficiency: float = 0.0

    total_cards_played: int = 0
    total_cards_drawn: int = 0

    total_damage_dealt: int = 0
    total_damage_to_face: int = 0
    total_damage_to_minions: int = 0

    total_attacks: int = 0
    total_minions_played: int = 0
    total_minions_killed: int = 0

    total_actions: int = 0
    total_decision_time: float = 0.0
    avg_decision_time: float = 0.0

    total_llm_tokens: int = 0
    total_errors: int = 0

    # Card play history
    cards_played_history: List[Dict] = field(default_factory=list)

    # Attack history
    attack_history: List[Dict] = field(default_factory=list)

    def complete(self, outcome: str = "unknown"):
        """Calculate final game statistics."""
        self.end_time = time.time()
        self.duration_seconds = self.end_time - self.start_time
        self.outcome = outcome
        self.total_turns = len(self.turns)

        # Aggregate from turns
        for turn in self.turns:
            self.total_mana_spent += turn.mana_spent
            self.total_mana_available += turn.mana_available
            self.total_mana_wasted += turn.mana_wasted
            self.total_cards_played += turn.cards_played
            self.total_cards_drawn += turn.cards_drawn
            self.total_damage_dealt += turn.total_damage_dealt
            self.total_damage_to_face += turn.damage_to_face
            self.total_damage_to_minions += turn.damage_to_minions
            self.total_attacks += turn.attacks_made
            self.total_minions_played += turn.minions_played
            self.total_minions_killed += turn.minions_killed
            self.total_actions += turn.total_actions
            self.total_decision_time += turn.total_decision_time
            self.total_errors += len(turn.errors)

            # Collect detailed histories
            self.cards_played_history.extend(turn.cards_played_details)
            self.attack_history.extend(turn.attack_details)

        # Calculate averages
        if self.total_mana_available > 0:
            self.overall_mana_efficiency = (self.total_mana_spent / self.total_mana_available) * 100

        if self.total_actions > 0:
            self.avg_decision_time = self.total_decision_time / self.total_actions

        # Get final health from last turn
        if self.turns:
            last_turn = self.turns[-1]
            self.final_player_health = last_turn.ending_player_health
            self.final_opponent_health = last_turn.ending_opponent_health

    def to_dict(self) -> Dict:
        return {
            "game_info": {
                "game_id": self.game_id,
                "start_time": self.start_time,
                "end_time": self.end_time,
                "duration_seconds": round(self.duration_seconds, 2),
                "experiment_name": self.experiment_name,
                "experiment_type": self.experiment_type,
                "llm_model": self.llm_model,
            },
            "outcome": {
                "result": self.outcome,
                "final_player_health": self.final_player_health,
                "final_opponent_health": self.final_opponent_health,
                "total_turns": self.total_turns,
            },
            "mana_stats": {
                "total_spent": self.total_mana_spent,
                "total_available": self.total_mana_available,
                "total_wasted": self.total_mana_wasted,
                "overall_efficiency_percent": round(self.overall_mana_efficiency, 1),
                "avg_spent_per_turn": round(self.total_mana_spent / max(1, self.total_turns), 1),
            },
            "card_stats": {
                "total_played": self.total_cards_played,
                "total_drawn": self.total_cards_drawn,
                "avg_per_turn": round(self.total_cards_played / max(1, self.total_turns), 2),
                "play_history": self.cards_played_history,
            },
            "combat_stats": {
                "total_damage_dealt": self.total_damage_dealt,
                "damage_to_face": self.total_damage_to_face,
                "damage_to_minions": self.total_damage_to_minions,
                "total_attacks": self.total_attacks,
                "avg_damage_per_turn": round(self.total_damage_dealt / max(1, self.total_turns), 2),
                "avg_damage_per_attack": round(self.total_damage_dealt / max(1, self.total_attacks), 2),
                "attack_history": self.attack_history,
            },
            "minion_stats": {
                "total_played": self.total_minions_played,
                "total_killed": self.total_minions_killed,
            },
            "action_stats": {
                "total_actions": self.total_actions,
                "avg_actions_per_turn": round(self.total_actions / max(1, self.total_turns), 2),
            },
            "timing_stats": {
                "total_decision_time": round(self.total_decision_time, 2),
                "avg_decision_time": round(self.avg_decision_time, 3),
            },
            "llm_stats": {
                "total_tokens": self.total_llm_tokens,
                "avg_tokens_per_action": round(self.total_llm_tokens / max(1, self.total_actions), 0),
            },
            "error_stats": {
                "total_errors": self.total_errors,
            },
            "turns": [t.to_dict() for t in self.turns],
        }


class GameDataCollector:
    """
    Comprehensive data collector for Hearthstone games.
    Singleton pattern for consistent tracking.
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
        self.current_game: Optional[GameRecord] = None
        self.current_turn: Optional[TurnRecord] = None
        self.current_action: Optional[ActionRecord] = None

        # Card details cache (from information gathering)
        self.card_details: Dict[int, CardInfo] = {}

        # Board state cache (from vision analysis)
        self.current_board_state: Optional[BoardState] = None

        # Minion details cache
        self.friendly_minions: List[MinionInfo] = []
        self.enemy_minions: List[MinionInfo] = []

        # Timing
        self._action_start_time: float = 0.0
        self._decision_start_time: float = 0.0

        # Action counter per turn
        self._action_count: int = 0

        # Output directory
        self.output_dir = os.path.join(config.work_dir, 'game_data')
        os.makedirs(self.output_dir, exist_ok=True)

        logger.info(f"GameDataCollector initialized. Output: {self.output_dir}")

    def reset(self):
        """Reset for a new game."""
        self._initialized = False
        self.__init__()

    # ==================== GAME LEVEL ====================

    def start_game(self, experiment_name: str = "", experiment_type: str = "",
                   llm_model: str = "") -> GameRecord:
        """Start tracking a new game."""
        game_id = datetime.now().strftime("%Y%m%d_%H%M%S")

        self.current_game = GameRecord(
            game_id=game_id,
            start_time=time.time(),
            experiment_name=experiment_name,
            experiment_type=experiment_type,
            llm_model=llm_model,
        )

        self.card_details = {}
        self.friendly_minions = []
        self.enemy_minions = []

        logger.info(f"[DATA] Game started: {game_id}")
        return self.current_game

    def end_game(self, outcome: str = "unknown"):
        """End the current game and save data."""
        if not self.current_game:
            logger.warn("[DATA] No game to end")
            return

        # Complete any ongoing turn
        if self.current_turn:
            self.end_turn()

        self.current_game.complete(outcome)
        self._save_game_data()
        self._print_game_summary()

        logger.info(f"[DATA] Game ended: {outcome}")

    # ==================== TURN LEVEL ====================

    def start_turn(self, turn_number: int) -> TurnRecord:
        """Start tracking a new turn."""
        # Complete previous turn if exists
        if self.current_turn:
            self.end_turn()

        self.current_turn = TurnRecord(
            turn_number=turn_number,
            start_time=time.time(),
        )
        self._action_count = 0

        if self.current_game:
            self.current_game.turns.append(self.current_turn)

        logger.debug(f"[DATA] Turn {turn_number} started")
        return self.current_turn

    def end_turn(self):
        """End the current turn."""
        if not self.current_turn:
            return

        # Complete any ongoing action
        if self.current_action:
            self.end_action(success=True)

        self.current_turn.complete()
        logger.debug(f"[DATA] Turn {self.current_turn.turn_number} ended - "
                    f"Actions: {self.current_turn.total_actions}, "
                    f"Damage: {self.current_turn.total_damage_dealt}, "
                    f"Mana: {self.current_turn.mana_spent}/{self.current_turn.mana_available}")

        self.current_turn = None

    def update_turn_start_state(self, mana: int, hand_size: int, player_health: int,
                                  opponent_health: int, friendly_minions: int, enemy_minions: int):
        """Update the starting state for the current turn."""
        if self.current_turn:
            self.current_turn.starting_mana = mana
            self.current_turn.mana_available = mana
            self.current_turn.starting_hand_size = hand_size
            self.current_turn.starting_player_health = player_health
            self.current_turn.starting_opponent_health = opponent_health
            self.current_turn.starting_friendly_minions = friendly_minions
            self.current_turn.starting_enemy_minions = enemy_minions

    def update_turn_end_state(self, mana: int, hand_size: int, player_health: int,
                               opponent_health: int, friendly_minions: int, enemy_minions: int):
        """Update the ending state for the current turn."""
        if self.current_turn:
            self.current_turn.ending_mana = mana
            self.current_turn.ending_hand_size = hand_size
            self.current_turn.ending_player_health = player_health
            self.current_turn.ending_opponent_health = opponent_health
            self.current_turn.ending_friendly_minions = friendly_minions
            self.current_turn.ending_enemy_minions = enemy_minions

    def set_strategic_mode(self, mode: str, reasoning: str = ""):
        """Set the strategic mode for the current turn."""
        if self.current_turn:
            self.current_turn.strategic_mode = mode
            self.current_turn.strategic_reasoning = reasoning

    # ==================== ACTION LEVEL ====================

    def start_action(self, action_type: str, action_string: str) -> ActionRecord:
        """Start tracking a new action."""
        self._action_count += 1
        self._action_start_time = time.time()

        turn_num = self.current_turn.turn_number if self.current_turn else 0

        self.current_action = ActionRecord(
            timestamp=time.time(),
            turn_number=turn_num,
            action_number=self._action_count,
            action_type=action_type,
            action_string=action_string,
            board_state_before=self.current_board_state,
        )

        return self.current_action

    def end_action(self, success: bool = True):
        """End the current action."""
        if not self.current_action:
            return

        self.current_action.success = success
        self.current_action.execution_time_seconds = time.time() - self._action_start_time

        if self.current_turn:
            self.current_turn.actions.append(self.current_action)

        self.current_action = None

    def record_card_play(self, card_index: int, mana_cost: int, card_name: str = "",
                         card_type: str = "", attack: int = 0, health: int = 0,
                         target_type: str = "board"):
        """Record a card being played with details."""
        if not self.current_turn:
            return

        # Update action record
        if self.current_action:
            self.current_action.card_index = card_index
            self.current_action.mana_cost = mana_cost
            self.current_action.target_type = target_type
            self.current_action.card_played = CardInfo(
                index=card_index,
                name=card_name,
                card_type=card_type,
                mana_cost=mana_cost,
                attack=attack,
                health=health,
            )

        # Update turn record
        self.current_turn.cards_played += 1
        self.current_turn.mana_spent += mana_cost

        if card_type.lower() == "minion":
            self.current_turn.minions_played += 1

        card_detail = {
            "turn": self.current_turn.turn_number,
            "card_index": card_index,
            "card_name": card_name,
            "card_type": card_type,
            "mana_cost": mana_cost,
            "attack": attack,
            "health": health,
            "target_type": target_type,
            "timestamp": time.time(),
        }
        self.current_turn.cards_played_details.append(card_detail)

        logger.debug(f"[DATA] Card played: {card_name} ({mana_cost} mana)")

    def record_attack(self, attacker_index: int, attacker_attack: int,
                      target_type: str, target_index: int = -1,
                      damage_dealt: int = 0):
        """Record an attack with damage details."""
        if not self.current_turn:
            return

        # Calculate damage if not provided
        if damage_dealt == 0:
            damage_dealt = attacker_attack

        # Update action record
        if self.current_action:
            self.current_action.attacker_index = attacker_index
            self.current_action.attacker_attack = attacker_attack
            self.current_action.target_index = target_index
            self.current_action.target_type_attack = target_type
            self.current_action.damage_dealt = damage_dealt

        # Update turn record
        self.current_turn.attacks_made += 1
        self.current_turn.total_damage_dealt += damage_dealt

        if target_type == "face":
            self.current_turn.damage_to_face += damage_dealt
        else:
            self.current_turn.damage_to_minions += damage_dealt

        attack_detail = {
            "turn": self.current_turn.turn_number,
            "attacker_index": attacker_index,
            "attacker_attack": attacker_attack,
            "target_type": target_type,
            "target_index": target_index,
            "damage_dealt": damage_dealt,
            "timestamp": time.time(),
        }
        self.current_turn.attack_details.append(attack_detail)

        logger.debug(f"[DATA] Attack: minion {attacker_index} ({attacker_attack} dmg) -> {target_type}")

    def record_minion_death(self, is_friendly: bool):
        """Record a minion death."""
        if self.current_turn:
            if is_friendly:
                self.current_turn.friendly_minions_lost += 1
            else:
                self.current_turn.minions_killed += 1

    def record_decision_time(self, duration: float):
        """Record decision time for current action."""
        if self.current_action:
            self.current_action.decision_time_seconds = duration

    def record_llm_usage(self, tokens: int, reasoning: str = ""):
        """Record LLM usage for current action."""
        if self.current_action:
            self.current_action.llm_tokens_used = tokens
            self.current_action.llm_reasoning = reasoning

        if self.current_game:
            self.current_game.total_llm_tokens += tokens

    def record_error(self, error_message: str):
        """Record an error during the turn."""
        if self.current_turn:
            self.current_turn.errors.append(error_message)

    # ==================== BOARD STATE ====================

    def update_board_state(self, player_health: int, opponent_health: int,
                           current_mana: int, max_mana: int,
                           cards_in_hand: int, playable_cards: List[int],
                           friendly_minions: List[Dict], enemy_minions: List[Dict],
                           attackable_minions: List[int]):
        """Update the current board state from vision analysis."""
        turn_num = self.current_turn.turn_number if self.current_turn else 0

        self.current_board_state = BoardState(
            timestamp=time.time(),
            turn_number=turn_num,
            player_health=player_health,
            opponent_health=opponent_health,
            current_mana=current_mana,
            max_mana=max_mana,
            cards_in_hand=cards_in_hand,
            playable_cards=playable_cards,
            attackable_minions=attackable_minions,
        )

        # Parse minion info
        self.friendly_minions = []
        for i, m in enumerate(friendly_minions):
            self.friendly_minions.append(MinionInfo(
                index=i,
                attack=m.get("attack", 0),
                health=m.get("health", 0),
                can_attack=i in attackable_minions,
            ))
            self.current_board_state.friendly_minions.append(self.friendly_minions[-1])

        self.enemy_minions = []
        for i, m in enumerate(enemy_minions):
            self.enemy_minions.append(MinionInfo(
                index=i,
                attack=m.get("attack", 0),
                health=m.get("health", 0),
            ))
            self.current_board_state.enemy_minions.append(self.enemy_minions[-1])

    def update_card_details(self, card_index: int, name: str, card_type: str,
                            mana_cost: int, attack: int = 0, health: int = 0,
                            card_text: str = "", is_playable: bool = False):
        """Cache card details from information gathering."""
        self.card_details[card_index] = CardInfo(
            index=card_index,
            name=name,
            card_type=card_type,
            mana_cost=mana_cost,
            attack=attack,
            health=health,
            card_text=card_text,
            is_playable=is_playable,
        )

    def get_card_details(self, card_index: int) -> Optional[CardInfo]:
        """Get cached card details."""
        return self.card_details.get(card_index)

    def get_minion_attack(self, minion_index: int, is_friendly: bool = True) -> int:
        """Get attack value for a minion."""
        minions = self.friendly_minions if is_friendly else self.enemy_minions
        for m in minions:
            if m.index == minion_index:
                return m.attack
        return 0

    # ==================== SAVE & OUTPUT ====================

    def _save_game_data(self):
        """Save game data to JSON file."""
        if not self.current_game:
            return

        filename = f"game_data_{self.current_game.game_id}.json"
        filepath = os.path.join(self.output_dir, filename)

        with open(filepath, 'w') as f:
            json.dump(self.current_game.to_dict(), f, indent=2)

        logger.info(f"[DATA] Game data saved to: {filepath}")

    def _print_game_summary(self):
        """Print a summary of the game data."""
        if not self.current_game:
            return

        g = self.current_game

        summary = f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                         GAME DATA COLLECTION SUMMARY                          ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Game ID: {g.game_id:<66} ║
║  Outcome: {g.outcome:<66} ║
║  Duration: {g.duration_seconds:.1f}s ({g.total_turns} turns){' ' * (54 - len(f'{g.duration_seconds:.1f}') - len(str(g.total_turns)))}║
╠══════════════════════════════════════════════════════════════════════════════╣
║  MANA USAGE                                                                   ║
║    Spent: {g.total_mana_spent}/{g.total_mana_available} ({g.overall_mana_efficiency:.1f}% efficiency){' ' * (46 - len(str(g.total_mana_spent)) - len(str(g.total_mana_available)))}║
║    Wasted: {g.total_mana_wasted:<64} ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  COMBAT                                                                       ║
║    Total Damage: {g.total_damage_dealt} (Face: {g.total_damage_to_face}, Minions: {g.total_damage_to_minions}){' ' * (35 - len(str(g.total_damage_dealt)) - len(str(g.total_damage_to_face)) - len(str(g.total_damage_to_minions)))}║
║    Total Attacks: {g.total_attacks:<57} ║
║    Avg Damage/Turn: {g.total_damage_dealt / max(1, g.total_turns):.1f}{' ' * (54 - len(f'{g.total_damage_dealt / max(1, g.total_turns):.1f}'))}║
╠══════════════════════════════════════════════════════════════════════════════╣
║  CARDS                                                                        ║
║    Cards Played: {g.total_cards_played:<59} ║
║    Minions Played: {g.total_minions_played:<57} ║
║    Avg Cards/Turn: {g.total_cards_played / max(1, g.total_turns):.1f}{' ' * (54 - len(f'{g.total_cards_played / max(1, g.total_turns):.1f}'))}║
╠══════════════════════════════════════════════════════════════════════════════╣
║  ACTIONS                                                                      ║
║    Total Actions: {g.total_actions:<58} ║
║    Avg Actions/Turn: {g.total_actions / max(1, g.total_turns):.1f}{' ' * (52 - len(f'{g.total_actions / max(1, g.total_turns):.1f}'))}║
║    Avg Decision Time: {g.avg_decision_time:.3f}s{' ' * (50 - len(f'{g.avg_decision_time:.3f}'))}║
╠══════════════════════════════════════════════════════════════════════════════╣
║  FINAL STATE                                                                  ║
║    Player Health: {g.final_player_health:<58} ║
║    Opponent Health: {g.final_opponent_health:<56} ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""
        logger.write(summary)

        # Print card play history
        if g.cards_played_history:
            logger.write("\n[DATA] Cards Played History:")
            for card in g.cards_played_history[:20]:  # Show first 20
                logger.write(f"  Turn {card['turn']}: {card['card_name']} "
                           f"({card['mana_cost']} mana, {card['card_type']})")

        # Print attack history
        if g.attack_history:
            logger.write("\n[DATA] Attack History:")
            for attack in g.attack_history[:20]:  # Show first 20
                logger.write(f"  Turn {attack['turn']}: Minion {attack['attacker_index']} "
                           f"({attack['attacker_attack']} atk) -> {attack['target_type']} "
                           f"({attack['damage_dealt']} dmg)")

    def get_current_game_stats(self) -> Dict[str, Any]:
        """Get current game statistics for real-time monitoring."""
        if not self.current_game:
            return {}

        g = self.current_game
        return {
            "game_id": g.game_id,
            "turns_completed": len(g.turns),
            "total_mana_spent": g.total_mana_spent,
            "total_damage_dealt": g.total_damage_dealt,
            "total_cards_played": g.total_cards_played,
            "current_turn": self.current_turn.turn_number if self.current_turn else 0,
            "current_turn_actions": self._action_count,
        }
