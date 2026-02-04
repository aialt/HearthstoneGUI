"""
Strategic Planning Provider for Hearthstone Agent

This module analyzes the game state and determines the overall strategic approach:
- Should we prioritize face damage (aggressive) or board control (defensive)?
- When should we trade minions vs go face?
- What's our win condition given current resources?
- Long-term resource management and turn planning

Strategic Modes:
- AGGRESSIVE: Prioritize face damage, ignore most trades
- DEFENSIVE: Prioritize board control, trade efficiently
- BALANCED: Mix of both, situation-dependent
- LETHAL_SETUP: Setting up for next-turn lethal
- SURVIVAL: Low on health, need to stabilize
"""

import json
from typing import Any, Dict
from copy import deepcopy

from agent.provider import BaseModuleProvider, BaseProvider
from agent.log import Logger
from agent.config import Config
from agent.memory import LocalMemory
from agent import constants
from agent.utils.json_utils import parse_semi_formatted_text

config = Config()
logger = Logger()
memory = LocalMemory()


class HearthstoneStrategicPlanningProvider(BaseProvider):
    """
    Provides strategic planning and long-term thinking for the Hearthstone agent.
    Analyzes game state to determine overall strategy and guide tactical decisions.
    """

    def __init__(self,
                 *args,
                 llm_provider: Any = None,
                 **kwargs):
        super(HearthstoneStrategicPlanningProvider, self).__init__()
        self.llm_provider = llm_provider
        self.memory = LocalMemory()
        logger.info("HearthstoneStrategicPlanningProvider initialized")

    @BaseProvider.write
    def __call__(self, *args, **kwargs):
        logger.info("--- Strategic Planning ---")

        params = deepcopy(self.memory.working_area)

        # Get game state and analyze
        game_state = self._extract_game_state(params)
        strategic_analysis = self._analyze_strategy(game_state)

        logger.info(f"State: HP {game_state['player_health']}/{game_state['opponent_health']} | Board: {game_state['board_control']} | Mode: {strategic_analysis['strategic_mode']}")

        # Use LLM for deeper strategic analysis
        llm_strategy = self._llm_strategic_analysis(game_state, strategic_analysis)

        # Combine rule-based and LLM analysis
        final_strategy = self._combine_strategies(strategic_analysis, llm_strategy)

        # Store strategy in memory for action planning
        # Each variable must be stored at top level for template substitution
        self.memory.update_info_history({
            "strategic_plan": final_strategy,
            "strategic_mode": final_strategy.get('strategic_mode', 'BALANCED'),
            "primary_goal": final_strategy.get('primary_goal', 'Play available cards and attack efficiently'),
            "play_priority": final_strategy.get('play_priority', 'tempo'),
            "attack_priority": final_strategy.get('attack_priority', 'mixed'),
            "should_trade": final_strategy.get('should_trade', 'situational'),
            "tactical_advice": final_strategy.get('tactical_advice', 'Play all available cards and use mana efficiently'),
            "turn_strategy": final_strategy
        })

        logger.info(f"Strategy: {final_strategy['strategic_mode']} | Goal: {final_strategy['primary_goal']} | Attack: {final_strategy['attack_priority']}")

        del params
        return final_strategy

    def _extract_game_state(self, params: Dict) -> Dict[str, Any]:
        """Extract relevant game state information from memory"""
        # Get info from recent information gathering
        info_history = self.memory.get_recent_history("info")

        player_health = 30
        opponent_health = 30
        current_mana = "0/0"
        cards_in_hand = 0
        playable_cards = []
        player_minions = 0
        opponent_minions = 0

        if info_history:
            latest_info = info_history[-1] if isinstance(info_history, list) else info_history

            # Extract health values
            if isinstance(latest_info, dict):
                # Safely parse health values with None checking
                player_health_val = latest_info.get("player_health", 30)
                opponent_health_val = latest_info.get("opponent_health", 30)

                try:
                    player_health = int(player_health_val) if player_health_val is not None else 30
                except (ValueError, TypeError):
                    player_health = 30

                try:
                    opponent_health = int(opponent_health_val) if opponent_health_val is not None else 30
                except (ValueError, TypeError):
                    opponent_health = 30

                current_mana = latest_info.get("current_mana", "0/0")
                if current_mana is None:
                    current_mana = "0/0"

                # Parse playable cards
                playable_text = latest_info.get("playable_cards", "")
                if playable_text and "none" not in str(playable_text).lower():
                    # Extract numbers from "Cards that can be played: 0, 2, 3"
                    try:
                        if ":" in str(playable_text):
                            cards_part = str(playable_text).split(":")[-1].strip()
                            playable_cards = [int(x.strip()) for x in cards_part.split(",") if x.strip().isdigit()]
                    except Exception as e:
                        logger.debug(f"Could not parse playable cards: {e}")
                        playable_cards = []

                # Parse card count
                cards_text = latest_info.get("cards_in_hand", "")
                if cards_text:
                    try:
                        cards_text_str = str(cards_text)
                        if "Total count:" in cards_text_str:
                            count_str = cards_text_str.split("Total count:")[1].split("\n")[0].strip()
                            cards_in_hand = int(count_str) if count_str.isdigit() else 0
                        elif "Number of cards:" in cards_text_str:
                            count_str = cards_text_str.split("Number of cards:")[1].strip().split()[0]
                            cards_in_hand = int(count_str) if count_str.isdigit() else 0
                    except Exception as e:
                        logger.debug(f"Could not parse card count: {e}")
                        cards_in_hand = 0

                # Parse board state
                board_state = latest_info.get("board_state", "")
                if board_state:
                    player_minions = board_state.lower().count("player") - 1  # Rough estimate
                    opponent_minions = board_state.lower().count("opponent") - 1

        # Parse current mana
        try:
            available_mana = int(current_mana.split('/')[0])
            total_mana = int(current_mana.split('/')[1])
        except:
            available_mana = 0
            total_mana = 0

        return {
            "player_health": player_health,
            "opponent_health": opponent_health,
            "current_mana": current_mana,
            "available_mana": available_mana,
            "total_mana": total_mana,
            "cards_in_hand": cards_in_hand,
            "playable_cards": playable_cards,
            "player_minions": player_minions,
            "opponent_minions": opponent_minions,
            "board_control": "player" if player_minions > opponent_minions else "opponent" if opponent_minions > player_minions else "neutral"
        }

    def _analyze_strategy(self, game_state: Dict) -> Dict[str, Any]:
        """
        Rule-based strategic analysis based on game state.
        Determines the overall strategic mode and priorities.
        """
        # Safely extract values with defaults for None
        player_hp = game_state.get('player_health') or 30
        opponent_hp = game_state.get('opponent_health') or 30
        board_control = game_state.get('board_control') or 'neutral'
        playable_cards_list = game_state.get('playable_cards') or []
        playable_cards = len(playable_cards_list) if playable_cards_list else 0
        available_mana = game_state.get('available_mana') or 0

        # Ensure values are integers
        try:
            player_hp = int(player_hp)
        except (ValueError, TypeError):
            player_hp = 30
        try:
            opponent_hp = int(opponent_hp)
        except (ValueError, TypeError):
            opponent_hp = 30
        try:
            available_mana = int(available_mana)
        except (ValueError, TypeError):
            available_mana = 0

        strategic_mode = "BALANCED"
        priority = "mixed"
        win_condition = "board_control"
        reasoning = ""

        # Check for lethal or near-lethal situations
        if opponent_hp <= 10 and playable_cards > 0:
            strategic_mode = "AGGRESSIVE"
            priority = "face_damage"
            win_condition = "burst_damage"
            reasoning = f"Opponent at {opponent_hp} health - prioritize face damage for potential lethal"

        # Check if we're in danger
        elif player_hp <= 10:
            strategic_mode = "SURVIVAL"
            priority = "board_control"
            win_condition = "stabilize"
            reasoning = f"Low health ({player_hp}) - need to stabilize and control board"

        # Check board state
        elif board_control == "player":
            strategic_mode = "AGGRESSIVE"
            priority = "face_damage"
            win_condition = "maintain_pressure"
            reasoning = "We control the board - push face damage while maintaining advantage"

        elif board_control == "opponent":
            strategic_mode = "DEFENSIVE"
            priority = "board_clear"
            win_condition = "regain_control"
            reasoning = "Opponent controls board - need to clear and regain control"

        # Resource advantage
        elif playable_cards > 2 and available_mana >= 5:
            strategic_mode = "AGGRESSIVE"
            priority = "spend_all_resources"
            win_condition = "tempo"
            reasoning = "Good resources available - maximize mana usage and tempo"

        else:
            strategic_mode = "BALANCED"
            priority = "value_trades"
            win_condition = "card_advantage"
            reasoning = "Neutral board state - focus on value and efficient trades"

        return {
            "strategic_mode": strategic_mode,
            "priority": priority,
            "win_condition": win_condition,
            "reasoning": reasoning,
            "player_health": player_hp,
            "opponent_health": opponent_hp,
            "board_control": board_control
        }

    def _llm_strategic_analysis(self, game_state: Dict, rule_analysis: Dict) -> Dict:
        """Use LLM for deeper strategic analysis"""
        template = """You are a Hearthstone strategy expert analyzing the current game situation.

GAME STATE:
- Player Health: {player_health}
- Opponent Health: {opponent_health}
- Current Mana: {current_mana}
- Cards in Hand: {cards_in_hand}
- Playable Cards: {num_playable}
- Board Control: {board_control}

INITIAL ANALYSIS (Rule-based):
- Strategic Mode: {strategic_mode}
- Priority: {priority}
- Win Condition: {win_condition}
- Reasoning: {reasoning}

Based on this information, provide strategic guidance:
1. Do you agree with the strategic mode, or would you recommend a different approach?
2. Should we prioritize face damage or board control?
3. Should we trade minions or go face with attacks?
4. What's our path to victory from this position?
5. Any specific tactical considerations?

Respond in the following format:

Recommended_Mode:
AGGRESSIVE/DEFENSIVE/BALANCED/SURVIVAL

Primary_Goal:
Brief description of what we should focus on

Play_Priority:
face_damage/board_control/tempo/value

Attack_Priority:
face/trade/mixed

Should_Trade_Minions:
yes/no/situational

Tactical_Advice:
Specific recommendations for this turn

Strategic_Reasoning:
Why this strategy is optimal"""

        # Safely extract values with defaults for template formatting
        player_health = game_state.get('player_health', 30)
        if player_health is None:
            player_health = 30
        opponent_health = game_state.get('opponent_health', 30)
        if opponent_health is None:
            opponent_health = 30
        current_mana = game_state.get('current_mana', '0/0')
        if current_mana is None:
            current_mana = '0/0'
        cards_in_hand = game_state.get('cards_in_hand', 0)
        if cards_in_hand is None:
            cards_in_hand = 0
        playable_cards = game_state.get('playable_cards', [])
        if playable_cards is None:
            playable_cards = []
        board_control = game_state.get('board_control', 'neutral')
        if board_control is None:
            board_control = 'neutral'

        # Format template with safe values
        formatted_template = template.format(
            player_health=player_health,
            opponent_health=opponent_health,
            current_mana=current_mana,
            cards_in_hand=cards_in_hand,
            num_playable=len(playable_cards),
            board_control=board_control,
            strategic_mode=rule_analysis.get('strategic_mode', 'BALANCED'),
            priority=rule_analysis.get('priority', 'mixed'),
            win_condition=rule_analysis.get('win_condition', 'board_control'),
            reasoning=rule_analysis.get('reasoning', '')
        )

        try:
            messages = self.llm_provider.assemble_prompt(template_str=formatted_template)
            response, _ = self.llm_provider.create_completion(messages)

            logger.debug(f"LLM Strategy Response:\n{response}")

            parsed = parse_semi_formatted_text(response)
            return parsed

        except Exception as e:
            logger.error(f"Error in LLM strategic analysis: {e}")
            return {}

    def _combine_strategies(self, rule_analysis: Dict, llm_analysis: Dict) -> Dict:
        """Combine rule-based and LLM analysis into final strategy"""

        # Start with rule-based analysis
        final = {
            "strategic_mode": rule_analysis['strategic_mode'],
            "priority": rule_analysis['priority'],
            "win_condition": rule_analysis['win_condition'],
            "reasoning": rule_analysis['reasoning']
        }

        # Incorporate LLM recommendations if available
        if llm_analysis:
            final['strategic_mode'] = llm_analysis.get('recommended_mode', final['strategic_mode'])
            final['primary_goal'] = llm_analysis.get('primary_goal', rule_analysis['win_condition'])
            final['play_priority'] = llm_analysis.get('play_priority', rule_analysis['priority'])
            final['attack_priority'] = llm_analysis.get('attack_priority', 'mixed')
            final['should_trade'] = llm_analysis.get('should_trade_minions', 'situational')
            final['tactical_advice'] = llm_analysis.get('tactical_advice', '')
            final['llm_reasoning'] = llm_analysis.get('strategic_reasoning', '')
        else:
            # Fallback if LLM analysis failed
            final['primary_goal'] = rule_analysis['win_condition']
            final['play_priority'] = rule_analysis['priority']
            final['attack_priority'] = 'face' if 'AGGRESSIVE' in final['strategic_mode'] else 'trade'
            final['should_trade'] = 'no' if 'AGGRESSIVE' in final['strategic_mode'] else 'yes'
            final['tactical_advice'] = rule_analysis['reasoning']

        return final
