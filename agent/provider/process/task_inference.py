from typing import Dict, Any
from copy import deepcopy

from agent import constants
from agent.log import Logger
from agent.config import Config
from agent.memory import LocalMemory
from agent.provider import BaseProvider

config = Config()
logger = Logger()
memory = LocalMemory()

class TaskInferencePreprocessProvider(BaseProvider):

    def __init__(self, *args,
                 gm: Any,
                 use_screenshot_augmented = False,
                 use_video = False,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.gm = gm
        self.use_screenshot_augmented = use_screenshot_augmented
        self.use_video = use_video

    def __call__(self):

        if not self.use_video:
            screenshot_path = memory.get_recent_history(constants.IMAGES_MEM_BUCKET)[-1]
            screenshot_augmnented_path = memory.get_recent_history(constants.AUGMENTED_IMAGES_MEM_BUCKET)[-1]

            if not self.use_screenshot_augmented:
                image_introduction = [
                    {
                        "introduction": "This screenshot is the current step of the game.",
                        "path": screenshot_path,
                        "assistant": ""
                    }
                ]
            else:
                image_introduction = [
                    {
                        "introduction": "This screenshot is the current step of the game.",
                        "path": screenshot_augmnented_path,
                        "assistant": ""
                    }
                ]

            processed_params = {
                "image_introduction": image_introduction
            }

        else:
            images = memory.get_recent_history(constants.IMAGES_MEM_BUCKET, config.event_count)
            reasonings = memory.get_recent_history('decision_making_reasoning', config.event_count)

            image_introduction = [
                {
                    "path": images[event_i],
                    "assistant": "",
                    "introduction": 'This is the {} screenshot of recent events. The description of this image: {}'.format(
                        ['first', 'second', 'third', 'fourth', 'fifth'][event_i], reasonings[event_i])
                } for event_i in range(config.event_count)
            ]

            processed_params = {
                "image_introduction": image_introduction,
                "event_count": config.event_count
            }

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

        # Get task and subtask descriptions
        task_description = memory.get_recent_history("task_description", k=1)
        task_description = task_description[0] if task_description else "Win the Hearthstone game"

        subtask_description = memory.get_recent_history("subtask_description", k=1)
        subtask_description = subtask_description[0] if subtask_description else "Evaluate the current game state"

        subtask_reasoning = memory.get_recent_history("subtask_reasoning", k=1)
        subtask_reasoning = subtask_reasoning[0] if subtask_reasoning else "No previous subtask reasoning"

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

        previous_summarization = memory.get_recent_history("summarization", k=1)
        previous_summarization = previous_summarization[0] if previous_summarization else "No previous summary"

        # Add strategic context and game state to processed params
        processed_params.update({
            "strategic_mode": strategic_plan.get("strategic_mode", "BALANCED"),
            "primary_goal": strategic_plan.get("primary_goal", "balanced_play"),
            "play_priority": strategic_plan.get("play_priority", "value"),
            "attack_priority": strategic_plan.get("attack_priority", "mixed"),
            "should_trade": strategic_plan.get("should_trade", "situational"),
            "tactical_advice": strategic_plan.get("tactical_advice", "Play efficiently"),
            "task_description": task_description,
            "subtask_description": subtask_description,
            "subtask_reasoning": subtask_reasoning,
            "cards_in_hand": cards_in_hand,
            "current_mana": current_mana,
            "playable_cards": playable_cards,
            "board_state": board_state,
            "attackable_minions": attackable_minions,
            "actions": actions,
            "self_reflection_reasoning": self_reflection_reasoning,
            "previous_summarization": previous_summarization
        })

        memory.working_area.update(processed_params)

        return processed_params

class TaskInferencePostprocessProvider(BaseProvider):

    def __init__(self,
                 *args,
                 use_subtask = False,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.use_subtask = use_subtask

    def __call__(self, response: Dict):

        processed_response = deepcopy(response)

        subtask_description = processed_response["subtask"]

        processed_response.update({
            "subtask_description": subtask_description
        })

        if not self.use_subtask:
            processed_response_keys = list(processed_response.keys())
            for key in processed_response_keys:
                if "subtask" in key:
                    processed_response.pop(key)

        memory.update_info_history(processed_response)

        return processed_response

