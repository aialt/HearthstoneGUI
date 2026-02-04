import os
from typing import Dict, Any, List
from copy import deepcopy

try:
    from groundingdino.util.inference import load_image
except:
    pass

from agent.log import Logger
from agent.config import Config
from agent.memory import LocalMemory
from agent.provider import BaseProvider
from agent.provider.others.task_guidance import TaskGuidanceProvider
from agent import constants
from agent.utils.check import is_valid_value
from agent.provider import VideoRecordProvider
from agent.utils.image_utils import save_annotate_frame
from agent.utils.image_utils import segment_toolbar, segment_new_icon, segement_inventory


config = Config()
logger = Logger()

class InformationGatheringPreprocessProvider(BaseProvider):

    def __init__(self, *args,
                 gm = Any,
                 use_screenshot_augmented = False,
                 use_task_guidance = False,
                 task_description = "",
                 **kwargs):

        super().__init__(*args, **kwargs)

        self.gm = gm
        self.memory = LocalMemory()
        self.task_guidance = TaskGuidanceProvider(task_description=task_description)

        self.use_screenshot_augmented = use_screenshot_augmented
        self.use_task_guidance = use_task_guidance


    def __call__(self):

        screenshot_path = self.memory.get_recent_history(constants.IMAGES_MEM_BUCKET)[-1]
        screenshot_augmnented_path = self.memory.get_recent_history(constants.AUGMENTED_IMAGES_MEM_BUCKET)[-1]

        if not self.use_screenshot_augmented:
            image_introduction = [
                {
                    "introduction": "This is a screenshot of the current moment in the game.",
                    "path": screenshot_path,
                    "assistant": ""
                }
            ]
        else:
            image_introduction = [
                {
                    "introduction": "This is a screenshot of the current moment in the game with multiple augmentation to help you understand it better. The screenshot is organized into a grid layout with 15 segments, arranged in 3 rows and 5 columns. Each segment in the grid is uniquely identified by coordinates, which are displayed at the center of each segment in white text. The layout also features color-coded bands for orientation: a blue band on the left side and a yellow band on the right side of the screenshot.",
                    "path": screenshot_augmnented_path,
                    "assistant": ""
                }
            ]

        processed_params = {
            "image_introduction": image_introduction
        }

        if self.use_task_guidance:
            task_description = self.task_guidance.get_task_guidance(use_last=False)
            processed_params["task_description"] = task_description

        self.memory.working_area.update(processed_params)

        return processed_params


class InformationGatheringPostprocessProvider(BaseProvider):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.memory = LocalMemory()


    def __call__(self, response: Dict):

        processed_response = deepcopy(response)

        if (constants.LAST_TASK_HORIZON in response and is_valid_value(response[constants.LAST_TASK_HORIZON])):
            long_horizon = True
        else:
            long_horizon = False

        if (constants.SCREEN_CLASSIFICATION in response and is_valid_value(response[constants.SCREEN_CLASSIFICATION])):
            screen_classification = response[constants.SCREEN_CLASSIFICATION]
        else:
            screen_classification = "None"

        processed_response.update({
            "long_horizon": long_horizon,
            "screen_classification": screen_classification
        })

        self.memory.update_info_history(processed_response)

        return processed_response

