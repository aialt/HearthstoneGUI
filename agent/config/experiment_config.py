"""
Experiment Configuration System for Hearthstone Agent

This module provides configuration for different experimental conditions:
- Baselines: Random Agent, Direct GPT-4o
- Ablations: No Self-Reflection, No Strategic Module
- LLM Variants: GPT-4o, GPT-5, Claude

Each experiment can be configured via command-line arguments or config files.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List
from enum import Enum
import json
import os


class ExperimentType(Enum):
    """Experiment types for evaluation"""
    # Full agent (default)
    FULL_AGENT = "full_agent"

    # Baselines
    RANDOM_AGENT = "random_agent"
    DIRECT_LLM = "direct_llm"

    # Ablations
    NO_SELF_REFLECTION = "no_self_reflection"
    NO_STRATEGIC_MODULE = "no_strategic_module"
    NO_REGIONS_NO_HOVER = "no_regions_no_hover"  # Vision ablation: full screenshot, no hovering

    # Combined ablations
    NO_REFLECTION_NO_STRATEGY = "no_reflection_no_strategy"


class LLMType(Enum):
    """Supported LLM types"""
    GPT4O = "gpt-4o"
    GPT5 = "gpt-5"  # o3 or gpt-5 when available
    CLAUDE_OPUS = "claude-opus"
    CLAUDE_SONNET = "claude-sonnet"


@dataclass
class ExperimentConfig:
    """Configuration for a single experiment"""

    # Experiment identification
    experiment_name: str = "full_agent"
    experiment_type: ExperimentType = ExperimentType.FULL_AGENT

    # LLM configuration for decision-making (action planning, strategic planning)
    llm_type: LLMType = LLMType.GPT4O
    llm_model_id: str = "gpt-4o-2024-05-13"

    # Vision LLM configuration (for card analysis, information gathering)
    # Defaults to GPT-4o to keep costs down while testing other LLMs for decisions
    vision_llm_type: LLMType = LLMType.GPT4O
    vision_llm_model_id: str = "gpt-4o-2024-05-13"
    use_separate_vision_llm: bool = True  # If True, use vision_llm for vision tasks

    # Module toggles (for ablations)
    use_self_reflection: bool = True
    use_strategic_planning: bool = True
    use_task_inference: bool = True
    use_information_gathering: bool = True

    # Vision ablation toggles
    use_region_based_extraction: bool = True  # False = use full screenshot instead of regions
    use_card_hover: bool = True  # False = skip hovering over cards for details

    # Strategic prompting toggle
    use_strategic_prompts: bool = True

    # For Direct LLM baseline
    use_modular_architecture: bool = True

    # Random agent settings
    random_seed: Optional[int] = None

    # Metrics and logging
    collect_detailed_metrics: bool = True
    log_llm_calls: bool = True
    log_action_reasoning: bool = True

    # Extra data points to collect
    track_action_distribution: bool = True
    track_decision_time: bool = True
    track_llm_token_usage: bool = True
    track_game_state_complexity: bool = True
    track_error_rate: bool = True

    # Output configuration
    output_dir: str = ""
    metrics_prefix: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary"""
        return {
            "experiment_name": self.experiment_name,
            "experiment_type": self.experiment_type.value,
            "llm_type": self.llm_type.value,
            "llm_model_id": self.llm_model_id,
            "vision_llm_type": self.vision_llm_type.value,
            "vision_llm_model_id": self.vision_llm_model_id,
            "use_separate_vision_llm": self.use_separate_vision_llm,
            "use_self_reflection": self.use_self_reflection,
            "use_strategic_planning": self.use_strategic_planning,
            "use_task_inference": self.use_task_inference,
            "use_information_gathering": self.use_information_gathering,
            "use_region_based_extraction": self.use_region_based_extraction,
            "use_card_hover": self.use_card_hover,
            "use_strategic_prompts": self.use_strategic_prompts,
            "use_modular_architecture": self.use_modular_architecture,
            "random_seed": self.random_seed,
            "collect_detailed_metrics": self.collect_detailed_metrics,
            "track_action_distribution": self.track_action_distribution,
            "track_decision_time": self.track_decision_time,
            "track_llm_token_usage": self.track_llm_token_usage,
            "track_game_state_complexity": self.track_game_state_complexity,
            "track_error_rate": self.track_error_rate,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ExperimentConfig':
        """Create config from dictionary"""
        config = cls()
        config.experiment_name = data.get("experiment_name", "full_agent")
        config.experiment_type = ExperimentType(data.get("experiment_type", "full_agent"))
        config.llm_type = LLMType(data.get("llm_type", "gpt-4o"))
        config.llm_model_id = data.get("llm_model_id", "gpt-4o-2024-05-13")
        config.vision_llm_type = LLMType(data.get("vision_llm_type", "gpt-4o"))
        config.vision_llm_model_id = data.get("vision_llm_model_id", "gpt-4o-2024-05-13")
        config.use_separate_vision_llm = data.get("use_separate_vision_llm", True)
        config.use_self_reflection = data.get("use_self_reflection", True)
        config.use_strategic_planning = data.get("use_strategic_planning", True)
        config.use_task_inference = data.get("use_task_inference", True)
        config.use_information_gathering = data.get("use_information_gathering", True)
        config.use_region_based_extraction = data.get("use_region_based_extraction", True)
        config.use_card_hover = data.get("use_card_hover", True)
        config.use_strategic_prompts = data.get("use_strategic_prompts", True)
        config.use_modular_architecture = data.get("use_modular_architecture", True)
        config.random_seed = data.get("random_seed", None)
        config.collect_detailed_metrics = data.get("collect_detailed_metrics", True)
        config.track_action_distribution = data.get("track_action_distribution", True)
        config.track_decision_time = data.get("track_decision_time", True)
        config.track_llm_token_usage = data.get("track_llm_token_usage", True)
        config.track_game_state_complexity = data.get("track_game_state_complexity", True)
        config.track_error_rate = data.get("track_error_rate", True)
        return config

    def save(self, filepath: str):
        """Save config to JSON file"""
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, filepath: str) -> 'ExperimentConfig':
        """Load config from JSON file"""
        with open(filepath, 'r') as f:
            return cls.from_dict(json.load(f))


# Predefined experiment configurations
EXPERIMENT_PRESETS: Dict[str, ExperimentConfig] = {
    # Full agent (control)
    "full_agent_gpt4o": ExperimentConfig(
        experiment_name="full_agent_gpt4o",
        experiment_type=ExperimentType.FULL_AGENT,
        llm_type=LLMType.GPT4O,
        llm_model_id="gpt-4o-2024-05-13",
    ),

    # Baseline 1: Random Agent
    "random_agent": ExperimentConfig(
        experiment_name="random_agent",
        experiment_type=ExperimentType.RANDOM_AGENT,
        use_self_reflection=False,
        use_strategic_planning=False,
        use_task_inference=False,
        use_information_gathering=False,  # Only use basic vision for valid actions
        use_strategic_prompts=False,
        use_modular_architecture=False,
    ),

    # Baseline 2: Direct GPT-4o (no modular architecture)
    "direct_gpt4o": ExperimentConfig(
        experiment_name="direct_gpt4o",
        experiment_type=ExperimentType.DIRECT_LLM,
        llm_type=LLMType.GPT4O,
        llm_model_id="gpt-4o-2024-05-13",
        use_self_reflection=False,
        use_strategic_planning=False,
        use_task_inference=False,
        use_strategic_prompts=False,
        use_modular_architecture=False,
    ),

    # Baseline 3: Direct GPT-4o with card hovering enabled
    # This gives the direct LLM more information about cards to compare
    "direct_gpt5_with_hover": ExperimentConfig(
        experiment_name="direct_gpt5_with_hover",
        experiment_type=ExperimentType.DIRECT_LLM,
        llm_type=LLMType.GPT5,
        llm_model_id="gpt-5.2-2025-12-11",
        use_self_reflection=False,
        use_strategic_planning=False,
        use_task_inference=False,
        use_strategic_prompts=False,
        use_modular_architecture=False,
        use_region_based_extraction=True,  # Use region-based extraction
        use_card_hover=True,  # Enable card hovering for detailed info
    ),

    # Ablation 1: No Self-Reflection
    "no_self_reflection": ExperimentConfig(
        experiment_name="no_self_reflection",
        experiment_type=ExperimentType.NO_SELF_REFLECTION,
        llm_type=LLMType.GPT4O,
        llm_model_id="gpt-4o-2024-05-13",
        use_self_reflection=False,
        use_strategic_planning=True,
        use_task_inference=True,
        use_strategic_prompts=True,
    ),

    # Ablation 2: No Strategic Module
    "no_strategic_module": ExperimentConfig(
        experiment_name="no_strategic_module",
        experiment_type=ExperimentType.NO_STRATEGIC_MODULE,
        llm_type=LLMType.GPT4O,
        llm_model_id="gpt-4o-2024-05-13",
        use_self_reflection=True,
        use_strategic_planning=False,
        use_task_inference=True,
        use_strategic_prompts=False,
    ),

    # Ablation 3: No Region-Based Extraction, No Hovering (Vision Ablation)
    # Uses full screenshot instead of cropped regions, skips card hovering
    "no_regions_no_hover": ExperimentConfig(
        experiment_name="no_regions_no_hover",
        experiment_type=ExperimentType.NO_REGIONS_NO_HOVER,
        llm_type=LLMType.GPT4O,
        llm_model_id="gpt-4o-2024-05-13",
        use_self_reflection=True,
        use_strategic_planning=True,
        use_task_inference=True,
        use_strategic_prompts=True,
        use_region_based_extraction=False,  # Use full screenshot
        use_card_hover=False,  # Skip hovering over cards
    ),

    # LLM Comparison: GPT-5
    "full_agent_gpt5": ExperimentConfig(
        experiment_name="full_agent_gpt5",
        experiment_type=ExperimentType.FULL_AGENT,
        llm_type=LLMType.GPT5,
        llm_model_id="o3-2025-04-16",  # or "gpt-5" when available
    ),

    # LLM Comparison: Claude Opus
    "full_agent_claude_opus": ExperimentConfig(
        experiment_name="full_agent_claude_opus",
        experiment_type=ExperimentType.FULL_AGENT,
        llm_type=LLMType.CLAUDE_OPUS,
        llm_model_id="claude-3-opus-20240229",
    ),

    # LLM Comparison: Claude Sonnet
    "full_agent_claude_sonnet": ExperimentConfig(
        experiment_name="full_agent_claude_sonnet",
        experiment_type=ExperimentType.FULL_AGENT,
        llm_type=LLMType.CLAUDE_SONNET,
        llm_model_id="claude-3-5-sonnet-20241022",
    ),

    # Direct LLM baselines for different models
    "direct_gpt5": ExperimentConfig(
        experiment_name="direct_gpt5",
        experiment_type=ExperimentType.DIRECT_LLM,
        llm_type=LLMType.GPT5,
        llm_model_id="o3-2025-04-16",
        use_self_reflection=False,
        use_strategic_planning=False,
        use_task_inference=False,
        use_strategic_prompts=False,
        use_modular_architecture=False,
    ),

    "direct_claude": ExperimentConfig(
        experiment_name="direct_claude",
        experiment_type=ExperimentType.DIRECT_LLM,
        llm_type=LLMType.CLAUDE_OPUS,
        llm_model_id="claude-3-opus-20240229",
        use_self_reflection=False,
        use_strategic_planning=False,
        use_task_inference=False,
        use_strategic_prompts=False,
        use_modular_architecture=False,
    ),
}


def get_experiment_config(experiment_name: str) -> ExperimentConfig:
    """Get experiment configuration by name"""
    if experiment_name in EXPERIMENT_PRESETS:
        return EXPERIMENT_PRESETS[experiment_name]
    else:
        raise ValueError(f"Unknown experiment: {experiment_name}. "
                        f"Available: {list(EXPERIMENT_PRESETS.keys())}")


def list_experiments() -> List[str]:
    """List all available experiment names"""
    return list(EXPERIMENT_PRESETS.keys())
