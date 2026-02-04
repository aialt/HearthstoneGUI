"""
Direct LLM Agent Baseline for Hearthstone

Baseline 2: Direct GPT-4o (or other LLM)
This baseline sends full screenshots directly to the LLM with a single
prompt instructing the model to analyze the game state and output the
next action as a skill invocation with parameters.

This approach employs:
- No modular architecture
- No region-based vision processing
- No strategic prompting

It represents the simplest possible vision-based approach using the same
underlying model.

Baseline 3: Direct LLM with Card Hover (Two-Phase)
- Phase 1: Analyze board, identify playable cards to inspect
- Phase 2: After hovering, receive card details and decide action
"""

import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple
from copy import deepcopy

from agent.provider import BaseProvider
from agent.log import Logger
from agent.config import Config
from agent.memory import LocalMemory
from agent.utils.encoding_utils import encode_data_to_base64_path

config = Config()
logger = Logger()


DIRECT_LLM_PROMPT = """You are playing Hearthstone. Look at this screenshot and decide on your next action.

Available actions (use exact format):
- play_card(card_index=X, num_cards_in_hand=Y) - Play a card from your hand (0-indexed from left)
- attack_opponent(minion_index=X, num_minions_on_board=Y) - Attack enemy hero with your minion
- attack_enemy_minion(attacker_index=X, target_index=Y, num_friendly=Z, num_enemy=W) - Attack enemy minion
- use_hero_power() - Use your hero power (costs 2 mana)
- end_turn() - End your turn

Important rules:
- Your cards are at the bottom of the screen
- Cards with a GREEN GLOW can be played (you have enough mana)
- Minions with a GREEN BORDER can attack this turn
- Minions on the left side of the board are yours
- Minions on the right side are your opponent's
- Your hero is at the bottom center, opponent's hero is at top center

Look at the screenshot and output ONLY ONE action in the exact Python format shown above.
Choose the best action to win the game.

Output format:
Action: <your action here>
"""


# Phase 1 Prompt: Analyze board and identify cards needing inspection
PHASE1_ANALYZE_PROMPT = """You are playing Hearthstone. Analyze this screenshot of the current game state.

STEP 1: ANALYZE THE BOARD
Look at the screenshot and identify:
1. Your current mana (blue crystals at bottom right)
2. Cards in your hand (bottom of screen) - count them from left to right (index 0, 1, 2...)
3. Which cards have a GREEN GLOW (playable - you have enough mana for them)
4. Your minions on the board (your side)
5. Enemy minions on the board (opponent's side)
6. Which of your minions have a GREEN BORDER (can attack this turn)
7. Your health and opponent's health

STEP 2: IDENTIFY PLAYABLE CARDS FOR INSPECTION
List the indices of cards that have a GREEN GLOW (playable cards).
I will hover over these cards to get their detailed information (name, type, effect, stats).

STEP 3: BOARD STATE SUMMARY
Provide a brief summary of the current board state.

You should respond in EXACTLY this format:

Mana:
X/Y (available/total)

Cards_in_hand:
Total: X cards

Playable_card_indices:
[list of indices with green glow, e.g., 0, 2, 3] or "none"

Player_minions:
Count: X, Can attack (green border): [indices]

Enemy_minions:
Count: X

Health:
Player: X, Opponent: Y

Board_summary:
Brief description of the situation
"""


# Phase 2 Prompt: Make decision with card details
PHASE2_DECIDE_PROMPT = """You are playing Hearthstone. Based on the board analysis and card details, decide your next action.

BOARD STATE:
{board_state}

DETAILED CARD INFORMATION (from hovering):
{card_details}

Available actions (use exact format):
- play_card_with_details(card_index=X, num_cards_in_hand=Y, card_type="Minion/Spell", card_text="...") - Play a card
- attack_opponent(minion_index=X, num_minions_on_board=Y) - Attack enemy hero with your minion
- attack_enemy_minion(attacker_index=X, target_index=Y, num_friendly=Z, num_enemy=W) - Attack enemy minion
- hero_attack_face() - Attack opponent with your hero (if weapon equipped - green border on hero)
- hero_attack_minion(target_index=X, num_enemy_minions=Y) - Attack enemy minion with hero weapon
- use_hero_power() - Use your hero power (costs 2 mana)
- end_turn() - End your turn

SPELL CARDS RULES:
- Damage spells (e.g., "Deal X damage"): Target enemy hero or minion
- Buff spells (e.g., "Give +X/+X"): Need friendly minions on board
- Removal spells (e.g., "Destroy"): Need enemy minions on board
- AoE/Draw spells: No target needed

DECISION RULES:
1. Play all playable cards before ending turn (use mana efficiently)
2. Attack with all minions that have green border
3. Use hero power if 2+ mana remaining
4. Check for lethal damage!

Think step by step:
1. What is the best card to play? (consider mana cost and effect)
2. What attacks should I make?
3. Am I missing lethal?

Output EXACTLY in this format:
Reasoning: <your reasoning>
Action: <your action in exact Python format>
"""


class DirectLLMAgentProvider(BaseProvider):
    """
    Direct LLM Agent that uses a single prompt with full screenshot.
    No modular architecture, no strategic prompting, no region processing.
    """

    def __init__(self,
                 llm_provider: Any = None,
                 gm: Any = None,
                 *args, **kwargs):
        super(DirectLLMAgentProvider, self).__init__()
        self.llm_provider = llm_provider
        self.gm = gm
        self.memory = LocalMemory()
        logger.info("DirectLLMAgentProvider initialized")

    def _capture_screenshot(self) -> str:
        """Capture current game screenshot."""
        if self.gm:
            return self.gm.capture_screen()
        return None

    def _create_vision_message(self, screenshot_path: str) -> List[Dict[str, Any]]:
        """Create a simple message with screenshot for the LLM."""
        messages = []

        # System message
        messages.append({
            "role": "system",
            "content": [{"type": "text", "text": "You are a Hearthstone AI player."}]
        })

        # User message with image
        content = [{"type": "text", "text": DIRECT_LLM_PROMPT}]

        # Add screenshot
        if screenshot_path and os.path.exists(screenshot_path):
            encoded_images = encode_data_to_base64_path(screenshot_path)
            for encoded_image in encoded_images:
                content.append({
                    "type": "image_url",
                    "image_url": {"url": encoded_image}
                })

        messages.append({
            "role": "user",
            "content": content
        })

        return messages

    def _parse_action(self, response: str) -> str:
        """Parse action from LLM response."""
        # Try to find action in "Action: ..." format
        action_match = re.search(r'Action:\s*(.+?)(?:\n|$)', response, re.IGNORECASE)
        if action_match:
            action = action_match.group(1).strip()
            return action

        # Try to find Python function call format
        func_patterns = [
            r'(play_card\([^)]+\))',
            r'(attack_opponent\([^)]+\))',
            r'(attack_enemy_minion\([^)]+\))',
            r'(use_hero_power\(\))',
            r'(end_turn\(\))',
        ]

        for pattern in func_patterns:
            match = re.search(pattern, response)
            if match:
                return match.group(1)

        # Default to end_turn if no valid action found
        logger.warn(f"Could not parse action from response: {response[:200]}")
        return "end_turn()"

    def _estimate_game_state_from_screenshot(self) -> Dict[str, Any]:
        """
        Get basic game state info.
        For direct LLM baseline, we don't do detailed analysis.
        """
        # Get any available info from memory
        info_history = self.memory.get_recent_history("info", k=1)

        game_state = {
            "has_screenshot": True,
            "estimated_cards": 0,
            "estimated_minions": 0,
        }

        if info_history:
            info = info_history[0] if isinstance(info_history, list) else info_history
            if isinstance(info, dict):
                # Try to get card count
                cards_text = str(info.get("cards_in_hand", ""))
                try:
                    if "Total count:" in cards_text:
                        count_str = cards_text.split("Total count:")[1].split("\n")[0].strip()
                        game_state["estimated_cards"] = int(count_str) if count_str.isdigit() else 0
                except:
                    pass

        return game_state

    @BaseProvider.write
    def __call__(self, *args, **kwargs) -> Dict[str, Any]:
        """
        Process screenshot and get action from LLM in a single call.
        """
        logger.info("\n" + "=" * 70)
        logger.info("DIRECT LLM AGENT - ACTION SELECTION")
        logger.info("=" * 70)

        # Get screenshot from memory or capture new one
        images = self.memory.get_recent_history("images", k=1)
        if images:
            screenshot_path = images[0] if isinstance(images, list) else images
        else:
            screenshot_path = self._capture_screenshot()

        if not screenshot_path:
            logger.error("No screenshot available")
            return {"action": "end_turn()", "reasoning": "No screenshot"}

        logger.info(f"Using screenshot: {screenshot_path}")

        # Create message with screenshot
        messages = self._create_vision_message(screenshot_path)

        # Get response from LLM
        try:
            response, info = self.llm_provider.create_completion(
                messages=messages,
                max_tokens=256,
                temperature=0.7,
            )

            logger.info(f"LLM Response: {response}")
            logger.info(f"Token usage: {info}")

            # Parse action from response
            action = self._parse_action(response)

            logger.info(f"Parsed Action: {action}")

        except Exception as e:
            logger.error(f"Error calling LLM: {e}")
            action = "end_turn()"
            response = f"Error: {e}"
            info = {}

        logger.info("=" * 70)

        # Store in memory
        # NOTE: skill_steps must be a list for SkillExecuteProvider
        self.memory.update_info_history({
            "decision_making_reasoning": f"Direct LLM: {response[:500]}",
            "actions": action,
            "skill_steps": [action],  # Must be a list for skill execution
            "direct_llm_response": response,
            "direct_llm_tokens": info.get("total_tokens", 0),
        })

        return {
            "action": action,
            "reasoning": response,
            "token_usage": info,
        }


class DirectLLMAgentWithHoverProvider(BaseProvider):
    """
    Two-Phase Direct LLM Agent with Card Hovering.

    Phase 1: Analyze board, identify playable cards
    Hover Phase: Get detailed card information
    Phase 2: Make decision with full card details
    """

    def __init__(self,
                 llm_provider: Any = None,
                 gm: Any = None,
                 vision_processor: Any = None,
                 vision_analyzer: Any = None,
                 *args, **kwargs):
        super(DirectLLMAgentWithHoverProvider, self).__init__()
        self.llm_provider = llm_provider
        self.gm = gm
        self.vision_processor = vision_processor
        self.vision_analyzer = vision_analyzer
        self.memory = LocalMemory()
        logger.info("DirectLLMAgentWithHoverProvider initialized (Two-Phase with Hover)")

    def _capture_screenshot(self) -> str:
        """Capture current game screenshot."""
        if self.gm:
            return self.gm.capture_screen()
        return None

    def _create_phase1_message(self, screenshot_path: str) -> List[Dict[str, Any]]:
        """Create Phase 1 message for board analysis."""
        messages = []

        messages.append({
            "role": "system",
            "content": [{"type": "text", "text": "You are a Hearthstone AI player analyzing the game state."}]
        })

        content = [{"type": "text", "text": PHASE1_ANALYZE_PROMPT}]

        if screenshot_path and os.path.exists(screenshot_path):
            encoded_images = encode_data_to_base64_path(screenshot_path)
            for encoded_image in encoded_images:
                content.append({
                    "type": "image_url",
                    "image_url": {"url": encoded_image}
                })

        messages.append({
            "role": "user",
            "content": content
        })

        return messages

    def _create_phase2_message(self, screenshot_path: str, board_state: str, card_details: str) -> List[Dict[str, Any]]:
        """Create Phase 2 message with card details for decision."""
        messages = []

        messages.append({
            "role": "system",
            "content": [{"type": "text", "text": "You are a Hearthstone AI player making action decisions."}]
        })

        prompt = PHASE2_DECIDE_PROMPT.format(
            board_state=board_state,
            card_details=card_details
        )

        content = [{"type": "text", "text": prompt}]

        # Include screenshot for reference
        if screenshot_path and os.path.exists(screenshot_path):
            encoded_images = encode_data_to_base64_path(screenshot_path)
            for encoded_image in encoded_images:
                content.append({
                    "type": "image_url",
                    "image_url": {"url": encoded_image}
                })

        messages.append({
            "role": "user",
            "content": content
        })

        return messages

    def _parse_phase1_response(self, response: str) -> Dict[str, Any]:
        """Parse Phase 1 response to extract board state and playable cards."""
        result = {
            "mana": "0/0",
            "cards_in_hand": 0,
            "playable_indices": [],
            "player_minions": 0,
            "attackable_indices": [],
            "enemy_minions": 0,
            "player_health": 30,
            "opponent_health": 30,
            "board_summary": "",
            "raw_response": response
        }

        # Parse mana
        mana_match = re.search(r'Mana:\s*(\d+/\d+)', response, re.IGNORECASE)
        if mana_match:
            result["mana"] = mana_match.group(1)

        # Parse cards in hand
        cards_match = re.search(r'Cards_in_hand:\s*Total:\s*(\d+)', response, re.IGNORECASE)
        if cards_match:
            result["cards_in_hand"] = int(cards_match.group(1))

        # Parse playable card indices
        playable_match = re.search(r'Playable_card_indices:\s*\[?([^\]\n]+)', response, re.IGNORECASE)
        if playable_match:
            indices_str = playable_match.group(1).strip()
            if "none" not in indices_str.lower():
                try:
                    result["playable_indices"] = [int(x.strip()) for x in indices_str.split(",") if x.strip().isdigit()]
                except:
                    pass

        # Parse player minions
        player_minions_match = re.search(r'Player_minions:\s*Count:\s*(\d+)', response, re.IGNORECASE)
        if player_minions_match:
            result["player_minions"] = int(player_minions_match.group(1))

        # Parse attackable indices
        attackable_match = re.search(r'Can attack.*?:\s*\[?([^\]\n]+)', response, re.IGNORECASE)
        if attackable_match:
            indices_str = attackable_match.group(1).strip()
            if "none" not in indices_str.lower():
                try:
                    result["attackable_indices"] = [int(x.strip()) for x in indices_str.split(",") if x.strip().isdigit()]
                except:
                    pass

        # Parse enemy minions
        enemy_minions_match = re.search(r'Enemy_minions:\s*Count:\s*(\d+)', response, re.IGNORECASE)
        if enemy_minions_match:
            result["enemy_minions"] = int(enemy_minions_match.group(1))

        # Parse health
        health_match = re.search(r'Health:\s*Player:\s*(\d+),\s*Opponent:\s*(\d+)', response, re.IGNORECASE)
        if health_match:
            result["player_health"] = int(health_match.group(1))
            result["opponent_health"] = int(health_match.group(2))

        # Parse board summary
        summary_match = re.search(r'Board_summary:\s*(.+?)(?:\n\n|$)', response, re.IGNORECASE | re.DOTALL)
        if summary_match:
            result["board_summary"] = summary_match.group(1).strip()

        return result

    def _hover_and_get_card_details(self, card_indices: List[int], num_cards: int) -> Dict[int, Dict]:
        """Hover over cards and get their details using vision analyzer."""
        card_details = {}

        if not self.vision_analyzer or not card_indices:
            return card_details

        for idx in card_indices:
            if idx >= num_cards:
                continue

            try:
                # Import and use hover skill
                from agent.environment.hearthstone.atomic_skills.basic_skills import hover_over_card

                logger.info(f"[Phase 1.5] Hovering over card at index {idx}")
                hover_over_card(idx, num_cards)
                time.sleep(0.8)  # Wait for card to enlarge

                # Capture screenshot of enlarged card
                screenshot_path = self._capture_screenshot()
                if screenshot_path:
                    # Analyze the card using vision analyzer
                    card_info = self.vision_analyzer.analyze_card_detail(screenshot_path)
                    if card_info:
                        card_details[idx] = {
                            "card_name": card_info.get("card_name", "Unknown"),
                            "mana_cost": card_info.get("mana_cost", "?"),
                            "card_type": card_info.get("card_type", "Unknown"),
                            "attack": card_info.get("attack", ""),
                            "health": card_info.get("health", ""),
                            "card_text": card_info.get("card_text", ""),
                        }
                        logger.info(f"Card {idx}: {card_details[idx].get('card_name')} - {card_details[idx].get('card_type')}")

                time.sleep(0.3)

            except Exception as e:
                logger.error(f"Error hovering over card {idx}: {e}")

        return card_details

    def _format_card_details(self, card_details: Dict[int, Dict]) -> str:
        """Format card details for Phase 2 prompt."""
        if not card_details:
            return "No card details available."

        lines = []
        for idx, info in sorted(card_details.items()):
            card_type = info.get("card_type", "Unknown")
            lines.append(f"Card {idx}:")
            lines.append(f"  Name: {info.get('card_name', 'Unknown')}")
            lines.append(f"  Mana Cost: {info.get('mana_cost', '?')}")
            lines.append(f"  Type: {card_type}")
            if card_type.lower() == "minion":
                lines.append(f"  Attack/Health: {info.get('attack', '?')}/{info.get('health', '?')}")
            if info.get("card_text"):
                lines.append(f"  Effect: {info.get('card_text')}")
            lines.append("")

        return "\n".join(lines)

    def _format_board_state(self, phase1_result: Dict) -> str:
        """Format board state for Phase 2 prompt."""
        lines = [
            f"Current Mana: {phase1_result['mana']}",
            f"Cards in Hand: {phase1_result['cards_in_hand']}",
            f"Playable Cards (green glow): {phase1_result['playable_indices'] or 'none'}",
            f"Your Minions on Board: {phase1_result['player_minions']}",
            f"Attackable Minions (green border): {phase1_result['attackable_indices'] or 'none'}",
            f"Enemy Minions on Board: {phase1_result['enemy_minions']}",
            f"Your Health: {phase1_result['player_health']}",
            f"Opponent Health: {phase1_result['opponent_health']}",
            f"",
            f"Situation: {phase1_result['board_summary']}",
        ]
        return "\n".join(lines)

    def _parse_action(self, response: str) -> str:
        """Parse action from Phase 2 response."""
        # Try to find action in "Action: ..." format
        action_match = re.search(r'Action:\s*(.+?)(?:\n|$)', response, re.IGNORECASE)
        if action_match:
            action = action_match.group(1).strip()
            return action

        # Try to find Python function call format
        # Use patterns that handle quoted strings with parentheses inside them
        # Pattern breakdown: match function name, then content that is either:
        # - not a quote or closing paren: [^)"']+
        # - a double-quoted string: "[^"]*"
        # - a single-quoted string: '[^']*'
        func_patterns = [
            r"(play_card_with_details\((?:[^)\"']+|\"[^\"]*\"|'[^']*')*\))",
            r"(play_card\((?:[^)\"']+|\"[^\"]*\"|'[^']*')*\))",
            r"(attack_opponent\((?:[^)\"']+|\"[^\"]*\"|'[^']*')*\))",
            r"(attack_enemy_minion\((?:[^)\"']+|\"[^\"]*\"|'[^']*')*\))",
            r'(hero_attack_face\(\))',
            r"(hero_attack_minion\((?:[^)\"']+|\"[^\"]*\"|'[^']*')*\))",
            r'(use_hero_power\(\))',
            r'(end_turn\(\))',
        ]

        for pattern in func_patterns:
            match = re.search(pattern, response)
            if match:
                return match.group(1)

        logger.warn(f"Could not parse action from response: {response[:200]}")
        return "end_turn()"

    @BaseProvider.write
    def __call__(self, *args, **kwargs) -> Dict[str, Any]:
        """
        Two-phase process:
        1. Analyze board and identify playable cards
        2. Hover to get card details
        3. Make decision with full information
        """
        logger.info("\n" + "=" * 70)
        logger.info("DIRECT LLM AGENT WITH HOVER - TWO-PHASE ACTION SELECTION")
        logger.info("=" * 70)

        # Get screenshot
        images = self.memory.get_recent_history("images", k=1)
        if images:
            screenshot_path = images[0] if isinstance(images, list) else images
        else:
            screenshot_path = self._capture_screenshot()

        if not screenshot_path:
            logger.error("No screenshot available")
            return {"action": "end_turn()", "reasoning": "No screenshot"}

        # ========== PHASE 1: Analyze Board ==========
        logger.info("\n--- PHASE 1: Board Analysis ---")

        messages_phase1 = self._create_phase1_message(screenshot_path)

        try:
            response_phase1, info_phase1 = self.llm_provider.create_completion(
                messages=messages_phase1,
                max_tokens=512,
                temperature=0.3,
            )
            logger.info(f"Phase 1 Response:\n{response_phase1}")

        except Exception as e:
            logger.error(f"Phase 1 Error: {e}")
            return {"action": "end_turn()", "reasoning": f"Phase 1 error: {e}"}

        # Parse Phase 1 response
        phase1_result = self._parse_phase1_response(response_phase1)
        logger.info(f"Playable cards identified: {phase1_result['playable_indices']}")
        logger.info(f"Cards in hand: {phase1_result['cards_in_hand']}")

        # ========== HOVER PHASE: Get Card Details ==========
        logger.info("\n--- HOVER PHASE: Getting Card Details ---")

        card_details = {}
        if phase1_result['playable_indices'] and phase1_result['cards_in_hand'] > 0:
            card_details = self._hover_and_get_card_details(
                phase1_result['playable_indices'],
                phase1_result['cards_in_hand']
            )
            logger.info(f"Retrieved details for {len(card_details)} cards")
        else:
            logger.info("No playable cards to hover over")

        # Capture fresh screenshot after hovering
        screenshot_path = self._capture_screenshot()

        # ========== PHASE 2: Make Decision ==========
        logger.info("\n--- PHASE 2: Action Decision ---")

        board_state_str = self._format_board_state(phase1_result)
        card_details_str = self._format_card_details(card_details)

        logger.info(f"Board State:\n{board_state_str}")
        logger.info(f"Card Details:\n{card_details_str}")

        messages_phase2 = self._create_phase2_message(screenshot_path, board_state_str, card_details_str)

        try:
            response_phase2, info_phase2 = self.llm_provider.create_completion(
                messages=messages_phase2,
                max_tokens=512,
                temperature=0.5,
            )
            logger.info(f"Phase 2 Response:\n{response_phase2}")

        except Exception as e:
            logger.error(f"Phase 2 Error: {e}")
            return {"action": "end_turn()", "reasoning": f"Phase 2 error: {e}"}

        # Parse action
        action = self._parse_action(response_phase2)
        logger.info(f"Final Action: {action}")

        logger.info("=" * 70)

        # Calculate total tokens
        total_tokens = info_phase1.get("total_tokens", 0) + info_phase2.get("total_tokens", 0)

        # Store in memory
        self.memory.update_info_history({
            "decision_making_reasoning": f"Two-Phase LLM:\nPhase 1: {response_phase1[:300]}\nPhase 2: {response_phase2[:300]}",
            "actions": action,
            "skill_steps": [action],
            "phase1_response": response_phase1,
            "phase2_response": response_phase2,
            "card_details": card_details,
            "direct_llm_tokens": total_tokens,
        })

        return {
            "action": action,
            "reasoning": response_phase2,
            "phase1_analysis": phase1_result,
            "card_details": card_details,
            "token_usage": {"total_tokens": total_tokens},
        }


class DirectLLMAgentRunner:
    """
    Simplified runner for the Direct LLM Agent baseline.
    Replaces the full modular pipeline with a single LLM call.
    """

    def __init__(self, llm_provider, gm, ui_control):
        self.llm_provider = llm_provider
        self.gm = gm
        self.ui_control = ui_control
        self.direct_agent = DirectLLMAgentProvider(
            llm_provider=llm_provider,
            gm=gm
        )
        self.memory = LocalMemory()
        logger.info("DirectLLMAgentRunner initialized")

    def run_turn(self) -> str:
        """
        Run a single turn with direct LLM action selection.
        Returns the action taken.
        """
        result = self.direct_agent()
        return result.get("action", "end_turn()")
