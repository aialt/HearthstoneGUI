"""
Random Agent Baseline for Hearthstone

Baseline 1: Random Agent
This baseline selects actions uniformly at random from the set of
syntactically valid actions, including:
- Playing any card in hand
- Attacking with any minion
- Using the hero power
- Ending the turn

The random agent provides a lower bound for performance,
establishing what can be achieved without any strategic reasoning.
"""

import random
from typing import List, Dict, Any, Optional, Tuple
from copy import deepcopy

from agent.provider import BaseProvider
from agent.log import Logger
from agent.config import Config
from agent.memory import LocalMemory

config = Config()
logger = Logger()


class RandomAgentProvider(BaseProvider):
    """
    Random Agent that selects actions uniformly at random.
    Used as a baseline for comparison with the full agent.
    """

    def __init__(self,
                 seed: Optional[int] = None,
                 *args, **kwargs):
        super(RandomAgentProvider, self).__init__()
        self.memory = LocalMemory()
        self.seed = seed
        if seed is not None:
            random.seed(seed)
        logger.info(f"RandomAgentProvider initialized (seed={seed})")

    def _parse_game_state(self, params: Dict) -> Dict[str, Any]:
        """
        Parse basic game state to determine valid actions.
        Uses minimal vision processing.
        """
        # Get game state from memory
        info_history = self.memory.get_recent_history("info", k=1)

        game_state = {
            "num_cards_in_hand": 0,
            "playable_card_indices": [],
            "num_minions_on_board": 0,
            "attackable_minion_indices": [],
            "num_enemy_minions": 0,
            "enemy_minion_indices": [],
            "can_use_hero_power": False,
            "current_mana": 0,
        }

        if info_history:
            info = info_history[0] if isinstance(info_history, list) else info_history

            if isinstance(info, dict):
                # Parse card count
                cards_text = str(info.get("cards_in_hand", ""))
                if "Total count:" in cards_text:
                    try:
                        count_str = cards_text.split("Total count:")[1].split("\n")[0].strip()
                        game_state["num_cards_in_hand"] = int(count_str) if count_str.isdigit() else 0
                    except:
                        pass
                elif "Number of cards:" in cards_text:
                    try:
                        count_str = cards_text.split("Number of cards:")[1].strip().split()[0]
                        game_state["num_cards_in_hand"] = int(count_str) if count_str.isdigit() else 0
                    except:
                        pass

                # Parse playable cards (cards with green border)
                playable_text = str(info.get("playable_cards", ""))
                if playable_text and "none" not in playable_text.lower():
                    try:
                        if ":" in playable_text:
                            cards_part = playable_text.split(":")[-1].strip()
                            game_state["playable_card_indices"] = [
                                int(x.strip()) for x in cards_part.split(",")
                                if x.strip().isdigit()
                            ]
                    except:
                        pass

                # Parse attackable minions (minions with green border)
                attackable_text = str(info.get("attackable_minions", ""))
                if attackable_text and "none" not in attackable_text.lower():
                    try:
                        # Parse "Minions that can attack: 0, 1, 2" format
                        if ":" in attackable_text:
                            minions_part = attackable_text.split(":")[-1].strip()
                            game_state["attackable_minion_indices"] = [
                                int(x.strip()) for x in minions_part.split(",")
                                if x.strip().isdigit()
                            ]
                        game_state["num_minions_on_board"] = len(game_state["attackable_minion_indices"])
                    except:
                        pass

                # Parse board state for enemy minions
                board_text = str(info.get("board_state", ""))
                if board_text:
                    try:
                        # Count enemy minions mentioned
                        if "opponent" in board_text.lower() or "enemy" in board_text.lower():
                            # Rough estimate - count occurrences
                            enemy_count = min(7, board_text.lower().count("minion"))
                            game_state["num_enemy_minions"] = max(0, enemy_count // 2)
                            game_state["enemy_minion_indices"] = list(range(game_state["num_enemy_minions"]))
                    except:
                        pass

                # Parse mana
                mana_text = str(info.get("current_mana", "0/0"))
                try:
                    game_state["current_mana"] = int(mana_text.split('/')[0])
                    # Can use hero power if we have 2+ mana
                    game_state["can_use_hero_power"] = game_state["current_mana"] >= 2
                except:
                    pass

        return game_state

    def _get_valid_actions(self, game_state: Dict) -> List[str]:
        """
        Generate list of all syntactically valid actions.
        """
        valid_actions = []
        num_cards = game_state["num_cards_in_hand"]

        # 1. Play card actions (only for playable cards with green border)
        for card_idx in game_state["playable_card_indices"]:
            valid_actions.append(
                f"play_card(card_index={card_idx}, num_cards_in_hand={num_cards})"
            )

        # 2. Attack opponent (face) actions
        for minion_idx in game_state["attackable_minion_indices"]:
            valid_actions.append(
                f"attack_opponent(minion_index={minion_idx}, num_minions_on_board={game_state['num_minions_on_board']})"
            )

        # 3. Attack enemy minion actions
        for attacker_idx in game_state["attackable_minion_indices"]:
            for target_idx in game_state["enemy_minion_indices"]:
                valid_actions.append(
                    f"attack_enemy_minion(attacker_index={attacker_idx}, target_index={target_idx}, "
                    f"num_friendly={game_state['num_minions_on_board']}, num_enemy={game_state['num_enemy_minions']})"
                )

        # 4. Hero power (if enough mana)
        if game_state["can_use_hero_power"]:
            valid_actions.append("use_hero_power()")

        # 5. End turn is always valid
        valid_actions.append("end_turn()")

        return valid_actions

    @BaseProvider.write
    def __call__(self, *args, **kwargs) -> Dict[str, Any]:
        """
        Select a random action from valid actions.
        """
        logger.info("\n" + "=" * 70)
        logger.info("RANDOM AGENT - ACTION SELECTION")
        logger.info("=" * 70)

        params = deepcopy(self.memory.working_area)

        # Parse game state
        game_state = self._parse_game_state(params)

        logger.info(f"Game State:")
        logger.info(f"  Cards in hand: {game_state['num_cards_in_hand']}")
        logger.info(f"  Playable cards: {game_state['playable_card_indices']}")
        logger.info(f"  Attackable minions: {game_state['attackable_minion_indices']}")
        logger.info(f"  Enemy minions: {game_state['num_enemy_minions']}")
        logger.info(f"  Current mana: {game_state['current_mana']}")

        # Get valid actions
        valid_actions = self._get_valid_actions(game_state)

        logger.info(f"\nValid Actions ({len(valid_actions)}):")
        for i, action in enumerate(valid_actions):
            logger.info(f"  {i}: {action}")

        # Select random action
        if not valid_actions:
            selected_action = "end_turn()"
            logger.warn("No valid actions found, defaulting to end_turn()")
        else:
            selected_action = random.choice(valid_actions)

        logger.info(f"\nSelected Action: {selected_action}")
        logger.info("=" * 70)

        # Store in memory for skill execution
        # NOTE: skill_steps must be a list for SkillExecuteProvider
        self.memory.update_info_history({
            "decision_making_reasoning": f"Random selection from {len(valid_actions)} valid actions",
            "actions": selected_action,
            "skill_steps": [selected_action],  # Must be a list for skill execution
            "random_agent_valid_actions": len(valid_actions),
            "random_agent_action_type": self._classify_action(selected_action),
        })

        del params
        return {
            "action": selected_action,
            "reasoning": "Random selection",
            "valid_action_count": len(valid_actions),
            "game_state": game_state,
        }

    def _classify_action(self, action: str) -> str:
        """Classify action type for metrics."""
        action_lower = action.lower()
        if "end_turn" in action_lower:
            return "end_turn"
        elif "play_card" in action_lower:
            return "play_card"
        elif "attack_opponent" in action_lower:
            return "attack_face"
        elif "attack_enemy_minion" in action_lower:
            return "attack_trade"
        elif "hero_power" in action_lower:
            return "hero_power"
        return "other"


class RandomAgentRunner:
    """
    Simplified runner for the Random Agent baseline.
    Replaces the full pipeline with random action selection.
    """

    def __init__(self, gm, ui_control, seed: Optional[int] = None):
        self.gm = gm
        self.ui_control = ui_control
        self.random_agent = RandomAgentProvider(seed=seed)
        self.memory = LocalMemory()
        logger.info("RandomAgentRunner initialized")

    def run_turn(self) -> str:
        """
        Run a single turn with random action selection.
        Returns the action taken.
        """
        result = self.random_agent()
        return result.get("action", "end_turn()")
