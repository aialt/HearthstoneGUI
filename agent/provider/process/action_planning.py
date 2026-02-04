from typing import Dict, Any
from copy import deepcopy

from agent.log import Logger
from agent.config import Config
from agent.memory import LocalMemory
from agent.provider import BaseProvider
from agent import constants

config = Config()
logger = Logger()
memory = LocalMemory()

class ActionPlanningPreprocessProvider(BaseProvider):

    def __init__(self, *args,
                 gm: Any,
                 use_screenshot_augmented = False,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.gm = gm
        self.use_screenshot_augmented = use_screenshot_augmented

    def __call__(self):

        prompts = [
            "This screenshot is the previous step of the game.",
            "This screenshot is the current step of the game."
        ]

        screenshot_paths = memory.get_recent_history("screenshot_path", k=config.action_planning_image_num)
        screenshot_augmnented_paths = memory.get_recent_history("screenshot_augmented_path", k=config.action_planning_image_num)

        if not self.use_screenshot_augmented:
            image_introduction = []
            for i in range(len(screenshot_paths), 0, -1):
                image_introduction.append(
                    {
                        "introduction": prompts[-i],
                        "path": screenshot_paths[-i],
                        "assistant": ""
                    })
        else:
            image_introduction = []
            for i in range(len(screenshot_augmnented_paths), 0, -1):
                image_introduction.append(
                    {
                        "introduction": prompts[-i],
                        "path": screenshot_augmnented_paths[-i],
                        "assistant": ""
                    })

        # Get strategic context from memory if available
        strategic_plan = memory.get_recent_history("strategic_plan", k=1)
        if strategic_plan:
            strategic_plan = strategic_plan[0] if isinstance(strategic_plan, list) else strategic_plan
        else:
            # Default values if strategic planning hasn't run
            strategic_plan = {
                "strategic_mode": "BALANCED",
                "primary_goal": "balanced_play",
                "play_priority": "value",
                "attack_priority": "mixed",
                "should_trade": "situational",
                "tactical_advice": "Play efficiently and make value trades"
            }

        # Get card details from memory if available
        card_details_history = memory.get_recent_history("card_details", k=1)
        card_details_text = "No detailed card information available"

        # Get hovered card indices from memory - ONLY these cards can be played
        hovered_cards_history = memory.get_recent_history("hovered_card_indices", k=1)
        hovered_card_indices = []
        if hovered_cards_history:
            hovered_card_indices = hovered_cards_history[0] if isinstance(hovered_cards_history, list) else hovered_cards_history
            if not isinstance(hovered_card_indices, list):
                hovered_card_indices = []

        if card_details_history:
            card_details_dict = card_details_history[0] if isinstance(card_details_history, list) else card_details_history

            # Check if card_details is already a formatted string (from _format_card_details)
            if isinstance(card_details_dict, str) and card_details_dict and "No detailed card information" not in card_details_dict:
                # It's already formatted, use it directly
                card_details_text = card_details_dict
            # Check if card_details_dict is a dictionary that needs formatting
            elif isinstance(card_details_dict, dict) and card_details_dict:
                try:
                    card_details_text = "Detailed card information (ONLY these cards can be played):\n"
                    for card_idx, details in card_details_dict.items():
                        if isinstance(details, dict):
                            card_details_text += f"\nCard at index {card_idx} [INSPECTED - CAN BE PLAYED]:\n"
                            card_details_text += f"  Name: {details.get('card_name', 'Unknown')}\n"
                            card_details_text += f"  Type: {details.get('card_type', 'Unknown')}\n"
                            card_details_text += f"  Mana Cost: {details.get('mana_cost', 'Unknown')}\n"
                            card_details_text += f"  Card Text: {details.get('card_text', 'No text')}\n"
                            if details.get('attack') and details.get('health'):
                                card_details_text += f"  Stats: {details.get('attack')}/{details.get('health')}\n"

                    # Add a clear summary of which cards can be played
                    card_details_text += f"\n*** PLAYABLE CARD INDICES (inspected): {list(card_details_dict.keys())} ***"
                    card_details_text += "\n*** Cards NOT in this list have NOT been inspected and CANNOT be played ***"
                except Exception as e:
                    logger.error(f"Error formatting card details: {e}")
                    card_details_text = "No detailed card information available"

        # Format hovered card indices for the prompt
        hovered_cards_text = ", ".join(str(i) for i in hovered_card_indices) if hovered_card_indices else "none"

        # Get subtask description
        subtask_description = memory.get_recent_history("subtask_description", k=1)
        subtask_description = subtask_description[0] if subtask_description else "Play the game optimally"

        # Get game state information
        cards_in_hand = memory.get_recent_history("cards_in_hand", k=1)
        cards_in_hand = cards_in_hand[0] if cards_in_hand else "Unknown"

        current_mana = memory.get_recent_history("current_mana", k=1)
        current_mana = current_mana[0] if current_mana else "Unknown"

        playable_cards = memory.get_recent_history("playable_cards", k=1)
        playable_cards = playable_cards[0] if playable_cards else "Unknown"

        board_state = memory.get_recent_history("board_state", k=1)
        board_state = board_state[0] if board_state else "Unknown"

        attackable_minions = memory.get_recent_history("attackable_minions", k=1)
        attackable_minions = attackable_minions[0] if attackable_minions else "No minions"

        # Get actions and reflection
        actions = memory.get_recent_history("actions", k=1)
        actions = actions[0] if actions else "None"

        self_reflection_reasoning = memory.get_recent_history("self_reflection_reasoning", k=1)
        self_reflection_reasoning = self_reflection_reasoning[0] if self_reflection_reasoning else "No previous reflection"

        history_summary = memory.get_recent_history("history_summary", k=1)
        history_summary = history_summary[0] if history_summary else "No previous history"

        # Get skill library
        skill_library = memory.get_recent_history("skill_library", k=1)
        skill_library = skill_library[0] if skill_library else "No skill library available"

        processed_params = {
            "image_introduction": image_introduction,
            "strategic_mode": strategic_plan.get("strategic_mode", "BALANCED"),
            "primary_goal": strategic_plan.get("primary_goal", "balanced_play"),
            "play_priority": strategic_plan.get("play_priority", "value"),
            "attack_priority": strategic_plan.get("attack_priority", "mixed"),
            "should_trade": strategic_plan.get("should_trade", "situational"),
            "tactical_advice": strategic_plan.get("tactical_advice", "Play efficiently"),
            "card_details": card_details_text,
            "hovered_card_indices": hovered_cards_text,
            "subtask_description": subtask_description,
            "cards_in_hand": cards_in_hand,
            "current_mana": current_mana,
            "playable_cards": playable_cards,
            "board_state": board_state,
            "attackable_minions": attackable_minions,
            "actions": actions,
            "self_reflection_reasoning": self_reflection_reasoning,
            "history_summary": history_summary,
            "skill_library": skill_library
        }

        memory.working_area.update(processed_params)

        return processed_params


class ActionPlanningPostprocessProvider(BaseProvider):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def __call__(self, response: Dict):

        processed_response = deepcopy(response)

        skill_steps = []
        if 'actions' in response:
            skill_steps = response['actions']

        if skill_steps:
            skill_steps = [i for i in skill_steps if i != '']
        else:
            skill_steps = ['']

        skill_steps = skill_steps[:config.number_of_execute_skills]

        if config.number_of_execute_skills > 1:
            actions = "[" + ",".join(skill_steps) + "]"
        else:
            actions = str(skill_steps[0])

        decision_making_reasoning = response['reasoning']

        processed_response.update({
            "actions": actions,
            "decision_making_reasoning": decision_making_reasoning,
            "skill_steps": skill_steps,
        })
        memory.update_info_history(processed_response)

        return processed_response
