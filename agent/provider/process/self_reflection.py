import os
from typing import Dict, Any, List
from copy import deepcopy

from agent.log import Logger
from agent.config import Config
from agent.memory import LocalMemory
from agent.provider import BaseProvider
from agent.provider import VideoRecordProvider
from agent.utils.check import is_valid_value
from agent import constants

config = Config()
logger = Logger()


class SelfReflectionPreprocessProvider(BaseProvider):

    def __init__(self, *args,
                 gm: Any,
                 use_screenshot_augmented = False,
                 use_video = False,
                 **kwargs):

        super().__init__(*args, **kwargs)

        self.gm = gm
        self.memory = LocalMemory()
        self.video_recorder = VideoRecordProvider(os.path.join(config.work_dir, 'video.mp4'))

        self.use_screenshot_augmented = use_screenshot_augmented
        self.use_video = use_video

    def __call__(self):

        if not self.use_video:
            prompts = [
                "This screenshot is the previous observation before executing the last action.",
                "This screenshot is the current observation after executing the last action."
            ]

            screenshot_paths = self.memory.get_recent_history(constants.IMAGES_MEM_BUCKET, k=config.action_planning_image_num)
            screenshot_augmnented_paths = self.memory.get_recent_history(constants.AUGMENTED_IMAGES_MEM_BUCKET, k=config.action_planning_image_num)

            if not self.use_screenshot_augmented:
                image_introduction = []
                for i in range(len(screenshot_paths), 0, -1):
                    image_introduction.append(
                        {
                            "introduction": prompts[-i],
                            "path": screenshot_paths[-i],
                            "assistant": "",
                            "resolution": "low"
                        })
            else:
                image_introduction = []
                for i in range(len(screenshot_augmnented_paths), 0, -1):
                    image_introduction.append(
                        {
                            "introduction": prompts[-i],
                            "path": screenshot_augmnented_paths[-i],
                            "assistant": "",
                            "resolution": "low"
                        })

            # Get strategic context from memory if available
            strategic_plan = self.memory.get_recent_history("strategic_plan", k=1)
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
            task_description = self.memory.get_recent_history("task_description", k=1)
            task_description = task_description[0] if task_description else "Win the Hearthstone game"

            subtask_description = self.memory.get_recent_history("subtask_description", k=1)
            subtask_description = subtask_description[0] if subtask_description else "Evaluate the current game state"

            # Get cards in hand - previous and current
            previous_cards = self.memory.get_recent_history("cards_in_hand", k=2)
            if len(previous_cards) >= 2:
                previous_cards_in_hand = previous_cards[-2]
                cards_in_hand = previous_cards[-1]
            elif len(previous_cards) == 1:
                previous_cards_in_hand = "Unknown"
                cards_in_hand = previous_cards[0]
            else:
                previous_cards_in_hand = "Unknown"
                cards_in_hand = "Unknown"

            # Get mana - previous and current
            previous_mana = self.memory.get_recent_history("current_mana", k=2)
            if len(previous_mana) >= 2:
                previous_current_mana = previous_mana[-2]
                current_mana = previous_mana[-1]
            elif len(previous_mana) == 1:
                previous_current_mana = "Unknown"
                current_mana = previous_mana[0]
            else:
                previous_current_mana = "Unknown"
                current_mana = "Unknown"

            # Get attackable minions - previous and current
            previous_attackable = self.memory.get_recent_history("attackable_minions", k=2)
            if len(previous_attackable) >= 2:
                previous_attackable_minions = previous_attackable[-2]
                attackable_minions = previous_attackable[-1]
            elif len(previous_attackable) == 1:
                previous_attackable_minions = "Unknown"
                attackable_minions = previous_attackable[0]
            else:
                previous_attackable_minions = "No minions"
                attackable_minions = "No minions"

            # Get actions and history summary
            actions = self.memory.get_recent_history("actions", k=1)
            actions = actions[0] if actions else "None"

            history_summary = self.memory.get_recent_history("history_summary", k=1)
            history_summary = history_summary[0] if history_summary else "No previous history"

            processed_params = {
                "image_introduction": image_introduction,
                "strategic_mode": strategic_plan.get("strategic_mode", "BALANCED"),
                "primary_goal": strategic_plan.get("primary_goal", "balanced_play"),
                "attack_priority": strategic_plan.get("attack_priority", "mixed"),
                "should_trade": strategic_plan.get("should_trade", "situational"),
                "task_description": task_description,
                "subtask_description": subtask_description,
                "previous_cards_in_hand": previous_cards_in_hand,
                "cards_in_hand": cards_in_hand,
                "previous_current_mana": previous_current_mana,
                "current_mana": current_mana,
                "previous_attackable_minions": previous_attackable_minions,
                "attackable_minions": attackable_minions,
                "actions": actions,
                "history_summary": history_summary
            }

        else:

            start_frame_id = self.memory.get_recent_history("start_frame_id", k=1)
            end_frame_id = self.memory.get_recent_history("end_frame_id", k=1)

            action_frames = []
            video_frames = self.video_recorder.get_frames(start_frame_id, end_frame_id)

            if len(video_frames) <= config.max_images_in_self_reflection * config.duplicate_frames + 1:
                action_frames = [frame[1] for frame in video_frames[1::config.duplicate_frames]]
            else:
                for i in range(config.max_images_in_self_reflection):
                    step = len(video_frames) // config.max_images_in_self_reflection * i + 1
                    action_frames.append(video_frames[step][1])

            image_introduction = [
                {
                    "introduction": "Here are the sequential frames of the character executing the last action.",
                    "path": action_frames,
                    "assistant": "",
                    "resolution": "low"
                }
            ]

            actions = self.memory.get_recent_history("actions", k=1)
            action_code = ""
            action_str = ""

            if is_valid_value(actions):
                pre_action = actions[0]
                pre_action_name, _ = self.gm.skill_registry.convert_expression_to_skill(pre_action)
                action_str = pre_action_name
                action_code, action_code_info = self.gm.get_skill_library_in_code(pre_action_name)
                action_code = action_code if action_code is not None else action_code_info

            processed_params = {
                "image_introduction": image_introduction,
                "actions": action_str,
                "action_code": action_code
            }

        self.memory.working_area.update(processed_params)

        return processed_params


class SelfReflectionPostprocessProvider(BaseProvider):

    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)

        self.memory = LocalMemory()


    def __call__(self, response: Dict):

        processed_response = deepcopy(response)

        processed_response = {
            key: processed_response[key] for key in processed_response
        }
        processed_response.update({
            "self_reflection_reasoning": processed_response.get("reasoning", "")
        })

        self.memory.update_info_history(processed_response)

        return processed_response


