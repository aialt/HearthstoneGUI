"""
Research Data Collector for Hearthstone Agent Experiments

Collects comprehensive data for three research questions:
- RQ1: Vision Accuracy (perception precision/recall)
- RQ2: Action Execution Reliability (control reliability)
- RQ3: Strategic Reasoning Quality (decision quality)

This module provides detailed data collection for ablation studies,
error classification, timing analysis, and expert review.
"""

import os
import json
import time
import copy
import shutil
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from collections import defaultdict

from agent.log import Logger
from agent.config import Config

logger = Logger()
config = Config()


# ============================================================================
# ENUMS AND CONSTANTS
# ============================================================================

class VisionErrorType(Enum):
    """Classification of vision errors for RQ1."""
    NONE = "none"  # Correct extraction
    FALSE_POSITIVE = "false_positive"  # Detected something not present
    FALSE_NEGATIVE = "false_negative"  # Missed something present
    MISREAD = "misread"  # Detected but wrong value (e.g., 3/4 vs 4/3)
    HALLUCINATION = "hallucination"  # Completely fabricated information


class ActionFailureType(Enum):
    """Classification of action execution failures for RQ2."""
    NONE = "none"  # Successful execution
    COORDINATE_ERROR = "coordinate_error"  # Wrong click location
    ANIMATION_CONFLICT = "animation_conflict"  # Action during animation
    CLICK_NOT_REGISTERED = "click_not_registered"  # Click didn't register
    STATE_CHANGE_INTERFERENCE = "state_change_interference"  # Game state changed
    TARGETING_ERROR = "targeting_error"  # Wrong target selected
    TIMEOUT = "timeout"  # Action timed out


class ActionType(Enum):
    """Types of game actions for RQ2."""
    PLAY_CARD = "play_card"
    ATTACK_FACE = "attack_face"
    ATTACK_MINION = "attack_minion"
    HERO_POWER = "hero_power"
    END_TURN = "end_turn"
    HOVER_CARD = "hover_card"
    OTHER = "other"


class StrategicPriority(Enum):
    """Priority order for RQ3 priority adherence tracking."""
    LETHAL = "lethal"  # Check for lethal first
    ATTACK = "attack"  # Attack with available minions
    PLAY = "play"  # Play cards
    END = "end"  # End turn


class DecisionQuality(Enum):
    """Expert review scoring for RQ3."""
    AGREE = 1  # Expert agrees with decision
    ACCEPTABLE = 0  # Decision is acceptable but not optimal
    DISAGREE = -1  # Expert disagrees with decision


# ============================================================================
# RQ1: VISION ACCURACY DATA STRUCTURES
# ============================================================================

@dataclass
class VisionExtractionRecord:
    """Record of a single vision extraction for RQ1."""
    timestamp: float
    turn_number: int

    # Source information
    screenshot_path: str = ""
    session_dir: str = ""

    # Ablation configuration
    ablation_config: Dict = field(default_factory=dict)
    # Example: {"region_based": True, "with_hover": True, "prompt_version": "v1"}

    # Extracted values (from LLM vision)
    extracted_values: Dict = field(default_factory=dict)
    # Example: {
    #   "player_health": 25,
    #   "opponent_health": 18,
    #   "current_mana": "5/7",
    #   "cards_in_hand": 3,
    #   "playable_cards": [0, 2],
    #   "player_minions": [{"attack": 3, "health": 2}, ...],
    #   "opponent_minions": [...],
    #   "attackable_minions": [0, 1]
    # }

    # Ground truth (from manual annotation)
    ground_truth: Dict = field(default_factory=dict)

    # Error classification
    errors: List[Dict] = field(default_factory=list)
    # Example: [{"field": "player_health", "error_type": "misread",
    #            "extracted": 25, "actual": 23}]

    # Raw LLM responses for debugging
    raw_responses: Dict = field(default_factory=dict)

    # Is this record annotated?
    is_annotated: bool = False
    annotation_timestamp: float = 0.0

    def to_dict(self) -> Dict:
        return {
            "timestamp": self.timestamp,
            "turn_number": self.turn_number,
            "screenshot_path": self.screenshot_path,
            "session_dir": self.session_dir,
            "ablation_config": self.ablation_config,
            "extracted_values": self.extracted_values,
            "ground_truth": self.ground_truth,
            "errors": self.errors,
            "raw_responses": self.raw_responses,
            "is_annotated": self.is_annotated,
            "annotation_timestamp": self.annotation_timestamp,
        }


@dataclass
class VisionAccuracyMetrics:
    """Aggregated metrics for RQ1 vision accuracy analysis."""
    total_extractions: int = 0
    annotated_extractions: int = 0

    # Per-field accuracy
    field_metrics: Dict[str, Dict] = field(default_factory=dict)
    # Example: {
    #   "player_health": {"correct": 45, "total": 50, "accuracy": 0.90},
    #   "cards_in_hand": {"correct": 48, "total": 50, "accuracy": 0.96}
    # }

    # Error type distribution
    error_distribution: Dict[str, int] = field(default_factory=dict)
    # Example: {"false_positive": 5, "false_negative": 3, "misread": 12, "hallucination": 1}

    # Ablation comparison
    ablation_results: Dict[str, Dict] = field(default_factory=dict)
    # Example: {
    #   "region_based_vs_full": {"region_accuracy": 0.92, "full_accuracy": 0.85},
    #   "with_hover_vs_without": {"with_hover": 0.95, "without_hover": 0.88}
    # }

    def to_dict(self) -> Dict:
        return asdict(self)


# ============================================================================
# RQ2: ACTION EXECUTION DATA STRUCTURES
# ============================================================================

@dataclass
class ActionExecutionRecord:
    """Record of a single action execution for RQ2."""
    timestamp: float
    turn_number: int
    action_number: int

    # Action information
    action_type: str = ""  # ActionType value
    action_string: str = ""  # Raw action command
    intended_action: Dict = field(default_factory=dict)  # Parsed intent

    # Execution result
    success: bool = True
    failure_type: str = "none"  # ActionFailureType value
    failure_details: str = ""

    # Timing metrics (all in seconds)
    mouse_move_start: float = 0.0
    mouse_move_end: float = 0.0
    click_timestamp: float = 0.0
    effect_detected_timestamp: float = 0.0
    total_execution_time: float = 0.0

    # Derived timing metrics
    mouse_duration: float = 0.0  # Time for mouse movement
    click_to_effect_delay: float = 0.0  # Time from click to visual effect

    # Coordinate information
    intended_coordinates: Tuple[int, int] = (0, 0)
    actual_coordinates: Tuple[int, int] = (0, 0)
    coordinate_deviation: float = 0.0

    # Recovery information
    was_retried: bool = False
    retry_count: int = 0
    detected_by_self_reflection: bool = False
    recovery_successful: bool = False

    # Pre/post state for verification
    pre_action_screenshot: str = ""
    post_action_screenshot: str = ""
    state_change_detected: bool = False
    expected_state_change: str = ""
    actual_state_change: str = ""

    def calculate_derived_metrics(self):
        """Calculate derived timing metrics."""
        if self.mouse_move_end > self.mouse_move_start:
            self.mouse_duration = self.mouse_move_end - self.mouse_move_start
        if self.effect_detected_timestamp > self.click_timestamp > 0:
            self.click_to_effect_delay = self.effect_detected_timestamp - self.click_timestamp

    def to_dict(self) -> Dict:
        return {
            "timestamp": self.timestamp,
            "turn_number": self.turn_number,
            "action_number": self.action_number,
            "action_type": self.action_type,
            "action_string": self.action_string,
            "intended_action": self.intended_action,
            "success": self.success,
            "failure_type": self.failure_type,
            "failure_details": self.failure_details,
            "timing": {
                "mouse_move_start": self.mouse_move_start,
                "mouse_move_end": self.mouse_move_end,
                "click_timestamp": self.click_timestamp,
                "effect_detected_timestamp": self.effect_detected_timestamp,
                "total_execution_time": self.total_execution_time,
                "mouse_duration": self.mouse_duration,
                "click_to_effect_delay": self.click_to_effect_delay,
            },
            "coordinates": {
                "intended": self.intended_coordinates,
                "actual": self.actual_coordinates,
                "deviation": self.coordinate_deviation,
            },
            "recovery": {
                "was_retried": self.was_retried,
                "retry_count": self.retry_count,
                "detected_by_self_reflection": self.detected_by_self_reflection,
                "recovery_successful": self.recovery_successful,
            },
            "verification": {
                "pre_action_screenshot": self.pre_action_screenshot,
                "post_action_screenshot": self.post_action_screenshot,
                "state_change_detected": self.state_change_detected,
                "expected_state_change": self.expected_state_change,
                "actual_state_change": self.actual_state_change,
            },
        }


@dataclass
class ActionReliabilityMetrics:
    """Aggregated metrics for RQ2 action execution reliability."""
    total_actions: int = 0
    successful_actions: int = 0
    failed_actions: int = 0

    # Per-action type success rates
    action_type_metrics: Dict[str, Dict] = field(default_factory=dict)
    # Example: {"play_card": {"total": 20, "success": 18, "rate": 0.90}, ...}

    # Timing statistics
    timing_stats: Dict[str, Dict] = field(default_factory=dict)
    # Example: {
    #   "mouse_duration": {"mean": 0.5, "std": 0.1, "min": 0.2, "max": 0.8},
    #   "click_to_effect_delay": {...},
    #   "total_execution_time": {...}
    # }

    # Failure analysis
    failure_distribution: Dict[str, int] = field(default_factory=dict)
    # Example: {"coordinate_error": 2, "animation_conflict": 3, ...}

    # Recovery statistics
    failures_detected_by_reflection: int = 0
    failures_successfully_retried: int = 0
    recovery_detection_rate: float = 0.0
    recovery_success_rate: float = 0.0

    def to_dict(self) -> Dict:
        return asdict(self)


# ============================================================================
# RQ3: STRATEGIC REASONING DATA STRUCTURES
# ============================================================================

@dataclass
class DecisionPointRecord:
    """Record of a strategic decision point for RQ3 expert review."""
    timestamp: float
    turn_number: int
    decision_id: str = ""

    # Game state context
    game_state: Dict = field(default_factory=dict)
    # Example: {
    #   "player_health": 20, "opponent_health": 15,
    #   "mana_available": 7, "cards_in_hand": 4,
    #   "player_board": [...], "opponent_board": [...],
    #   "attackable_minions": [0, 1], "playable_cards": [0, 2, 3]
    # }

    # Vision verification (linking to RQ1)
    vision_verified_correct: bool = False
    vision_record_id: str = ""

    # Decision made
    action_taken: str = ""
    action_type: str = ""
    reasoning: str = ""  # LLM reasoning

    # Alternative actions considered
    alternative_actions: List[str] = field(default_factory=list)

    # Strategic analysis
    strategic_mode: str = ""  # AGGRESSIVE, DEFENSIVE, BALANCED, etc.
    lethal_available: bool = False
    lethal_recognized: bool = False

    # Priority adherence (Lethal > Attack > Play > End)
    followed_priority: bool = False
    expected_priority_action: str = ""
    priority_deviation_reason: str = ""

    # Expert review fields (filled during annotation)
    expert_score: int = 0  # -1, 0, or 1
    expert_category: str = ""  # "target_selection", "sequencing", "lethal_recognition"
    expert_notes: str = ""
    is_reviewed: bool = False

    def to_dict(self) -> Dict:
        return {
            "timestamp": self.timestamp,
            "turn_number": self.turn_number,
            "decision_id": self.decision_id,
            "game_state": self.game_state,
            "vision_verification": {
                "verified_correct": self.vision_verified_correct,
                "vision_record_id": self.vision_record_id,
            },
            "decision": {
                "action_taken": self.action_taken,
                "action_type": self.action_type,
                "reasoning": self.reasoning[:500] if self.reasoning else "",
                "alternative_actions": self.alternative_actions,
            },
            "strategy": {
                "mode": self.strategic_mode,
                "lethal_available": self.lethal_available,
                "lethal_recognized": self.lethal_recognized,
            },
            "priority": {
                "followed_priority": self.followed_priority,
                "expected_action": self.expected_priority_action,
                "deviation_reason": self.priority_deviation_reason,
            },
            "expert_review": {
                "score": self.expert_score,
                "category": self.expert_category,
                "notes": self.expert_notes,
                "is_reviewed": self.is_reviewed,
            },
        }


@dataclass
class TurnEfficiencyRecord:
    """Efficiency metrics for a single turn (RQ3)."""
    turn_number: int
    timestamp: float

    # Mana efficiency - track start and end values
    mana_at_turn_start: int = 0  # Mana available at start of turn
    mana_at_turn_end: int = 0    # Mana remaining at end of turn
    mana_spent: int = 0          # Total mana spent on cards this turn
    mana_wasted: int = 0         # Unspent mana (mana_at_turn_end when turn ends)
    mana_efficiency: float = 0.0  # mana_spent / mana_at_turn_start

    # Attack efficiency
    attackable_minions_at_start: int = 0  # Minions that could attack at turn start
    attacks_made: int = 0
    missed_attacks: int = 0  # attackable_at_start - attacks_made
    attack_efficiency: float = 0.0

    # Damage efficiency
    potential_damage: int = 0  # Sum of attackable minion attacks at turn start
    actual_damage_dealt: int = 0  # Actual damage dealt to opponent
    damage_to_face: int = 0      # Damage dealt to opponent hero
    damage_to_minions: int = 0   # Damage dealt to minions (trades)
    damage_efficiency: float = 0.0

    # Card efficiency
    playable_cards_at_start: int = 0  # Cards that could be played at turn start
    cards_played: int = 0
    cards_missed: int = 0
    card_play_efficiency: float = 0.0

    # Action tracking
    total_actions: int = 0  # Total actions taken this turn
    action_sequence: List[str] = field(default_factory=list)  # Ordered list of actions

    # Priority adherence
    followed_lethal_check: bool = True
    followed_attack_priority: bool = True
    followed_play_priority: bool = True
    priority_score: float = 1.0  # 0-1 score

    def calculate_metrics(self):
        """Calculate derived efficiency metrics at end of turn."""
        # Mana efficiency: how much of available mana was used
        if self.mana_at_turn_start > 0:
            # Mana spent is what we actually tracked from card plays
            # Mana wasted is what's left at end of turn
            self.mana_wasted = self.mana_at_turn_end
            self.mana_efficiency = self.mana_spent / self.mana_at_turn_start
        else:
            self.mana_wasted = 0
            self.mana_efficiency = 0.0

        # Attack efficiency: how many attackable minions actually attacked
        if self.attackable_minions_at_start > 0:
            self.attack_efficiency = self.attacks_made / self.attackable_minions_at_start
        self.missed_attacks = max(0, self.attackable_minions_at_start - self.attacks_made)

        # Damage efficiency: how much potential damage was actually dealt
        if self.potential_damage > 0:
            self.damage_efficiency = self.actual_damage_dealt / self.potential_damage

        # Card efficiency: how many playable cards were played
        if self.playable_cards_at_start > 0:
            self.card_play_efficiency = self.cards_played / self.playable_cards_at_start
        self.cards_missed = max(0, self.playable_cards_at_start - self.cards_played)

        # Priority score (weighted)
        priority_checks = [
            (self.followed_lethal_check, 0.5),  # Lethal is most important
            (self.followed_attack_priority, 0.3),
            (self.followed_play_priority, 0.2),
        ]
        self.priority_score = sum(w for check, w in priority_checks if check)

    def to_dict(self) -> Dict:
        return {
            "turn_number": self.turn_number,
            "timestamp": self.timestamp,
            "mana": {
                "at_turn_start": self.mana_at_turn_start,
                "at_turn_end": self.mana_at_turn_end,
                "spent": self.mana_spent,
                "wasted": self.mana_wasted,
                "efficiency": round(self.mana_efficiency, 3),
            },
            "attacks": {
                "attackable_at_start": self.attackable_minions_at_start,
                "attacks_made": self.attacks_made,
                "missed_attacks": self.missed_attacks,
                "efficiency": round(self.attack_efficiency, 3),
            },
            "damage": {
                "potential": self.potential_damage,
                "actual": self.actual_damage_dealt,
                "to_face": self.damage_to_face,
                "to_minions": self.damage_to_minions,
                "efficiency": round(self.damage_efficiency, 3),
            },
            "cards": {
                "playable_at_start": self.playable_cards_at_start,
                "played": self.cards_played,
                "missed": self.cards_missed,
                "efficiency": round(self.card_play_efficiency, 3),
            },
            "actions": {
                "total": self.total_actions,
                "sequence": self.action_sequence,
            },
            "priority": {
                "lethal_check": self.followed_lethal_check,
                "attack_priority": self.followed_attack_priority,
                "play_priority": self.followed_play_priority,
                "score": round(self.priority_score, 3),
            },
        }


@dataclass
class StrategicReasoningMetrics:
    """Aggregated metrics for RQ3 strategic reasoning quality."""
    total_games: int = 0
    wins: int = 0
    losses: int = 0
    win_rate: float = 0.0

    # Per-turn efficiency averages
    avg_mana_wasted_per_turn: float = 0.0
    avg_missed_attacks_per_turn: float = 0.0
    avg_mana_efficiency: float = 0.0
    avg_attack_efficiency: float = 0.0

    # Priority adherence
    total_priority_checks: int = 0
    priority_adherence_rate: float = 0.0  # % of turns following Lethal > Attack > Play > End

    # Expert review results
    total_reviewed_decisions: int = 0
    expert_scores: Dict[str, int] = field(default_factory=dict)  # {category: sum_of_scores}
    avg_expert_score: float = 0.0

    # Conditional analysis (only on verified correct vision)
    verified_decisions: int = 0
    verified_good_decisions: int = 0
    reasoning_accuracy_given_correct_vision: float = 0.0

    def to_dict(self) -> Dict:
        return asdict(self)


# ============================================================================
# MAIN RESEARCH DATA COLLECTOR CLASS
# ============================================================================

class ResearchDataCollector:
    """
    Comprehensive data collector for all three research questions.
    Singleton pattern for consistent tracking across the pipeline.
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

        # Current session info
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.experiment_name = ""
        self.experiment_type = ""
        self.ablation_config = {}

        # RQ1: Vision Accuracy
        self.vision_records: List[VisionExtractionRecord] = []
        self.current_vision_record: Optional[VisionExtractionRecord] = None
        self.vision_metrics = VisionAccuracyMetrics()

        # RQ2: Action Execution
        self.action_records: List[ActionExecutionRecord] = []
        self.current_action_record: Optional[ActionExecutionRecord] = None
        self.action_metrics = ActionReliabilityMetrics()
        self._action_count = 0

        # RQ3: Strategic Reasoning
        self.decision_records: List[DecisionPointRecord] = []
        self.turn_efficiency_records: List[TurnEfficiencyRecord] = []
        self.current_turn_efficiency: Optional[TurnEfficiencyRecord] = None
        self.reasoning_metrics = StrategicReasoningMetrics()

        # Game tracking
        self.current_turn_number = 0
        self.game_outcomes: List[str] = []

        # Output directories
        self.output_dir = os.path.join(config.work_dir, 'research_data')
        self.vision_data_dir = os.path.join(self.output_dir, 'rq1_vision')
        self.action_data_dir = os.path.join(self.output_dir, 'rq2_actions')
        self.reasoning_data_dir = os.path.join(self.output_dir, 'rq3_reasoning')
        self.annotation_dir = os.path.join(self.output_dir, 'annotations')

        os.makedirs(self.vision_data_dir, exist_ok=True)
        os.makedirs(self.action_data_dir, exist_ok=True)
        os.makedirs(self.reasoning_data_dir, exist_ok=True)
        os.makedirs(self.annotation_dir, exist_ok=True)

        logger.info(f"ResearchDataCollector initialized. Session: {self.session_id}")
        logger.info(f"Output directory: {self.output_dir}")

    def reset(self):
        """Reset for a new session."""
        self._initialized = False
        self.__init__()

    def set_experiment_config(self, name: str, exp_type: str, ablation_config: Dict = None):
        """Set experiment configuration."""
        self.experiment_name = name
        self.experiment_type = exp_type
        self.ablation_config = ablation_config or {}
        logger.info(f"Experiment: {name}, Type: {exp_type}")
        if ablation_config:
            logger.info(f"Ablation config: {ablation_config}")

    # ========================================================================
    # RQ1: VISION ACCURACY METHODS
    # ========================================================================

    def start_vision_extraction(self, turn_number: int, screenshot_path: str,
                                 session_dir: str = "") -> VisionExtractionRecord:
        """Start recording a vision extraction."""
        self.current_vision_record = VisionExtractionRecord(
            timestamp=time.time(),
            turn_number=turn_number,
            screenshot_path=screenshot_path,
            session_dir=session_dir,
            ablation_config=copy.deepcopy(self.ablation_config),
        )
        return self.current_vision_record

    def record_vision_extraction(self, field_name: str, extracted_value: Any,
                                  raw_response: str = ""):
        """Record an extracted value from vision."""
        if not self.current_vision_record:
            return

        self.current_vision_record.extracted_values[field_name] = extracted_value
        if raw_response:
            self.current_vision_record.raw_responses[field_name] = raw_response

    def record_vision_raw_response(self, region: str, response: str):
        """Record raw LLM response for a vision region."""
        if self.current_vision_record:
            self.current_vision_record.raw_responses[region] = response

    def end_vision_extraction(self):
        """End current vision extraction and save it."""
        if not self.current_vision_record:
            return

        self.vision_records.append(self.current_vision_record)
        self.vision_metrics.total_extractions += 1

        # Save individual record for annotation
        record_id = f"vision_{self.session_id}_{len(self.vision_records):04d}"
        self._save_vision_record(record_id, self.current_vision_record)

        self.current_vision_record = None

    def annotate_vision_record(self, record_index: int, ground_truth: Dict,
                                errors: List[Dict] = None):
        """
        Add ground truth annotation to a vision record.
        This should be called during manual annotation phase.
        """
        if record_index >= len(self.vision_records):
            logger.warn(f"Invalid vision record index: {record_index}")
            return

        record = self.vision_records[record_index]
        record.ground_truth = ground_truth
        record.errors = errors or []
        record.is_annotated = True
        record.annotation_timestamp = time.time()

        self.vision_metrics.annotated_extractions += 1

        # Update error distribution
        for error in record.errors:
            error_type = error.get("error_type", "unknown")
            self.vision_metrics.error_distribution[error_type] = \
                self.vision_metrics.error_distribution.get(error_type, 0) + 1

    def compare_vision_to_ground_truth(self, extracted: Dict, ground_truth: Dict) -> List[Dict]:
        """
        Compare extracted values to ground truth and classify errors.
        Returns a list of error records.
        """
        errors = []

        # Fields to compare
        comparison_fields = [
            ("player_health", "numeric"),
            ("opponent_health", "numeric"),
            ("current_mana", "mana"),
            ("cards_in_hand", "numeric"),
            ("playable_cards", "list"),
            ("attackable_minions", "list"),
            ("player_minions", "minion_list"),
            ("opponent_minions", "minion_list"),
        ]

        for field_name, field_type in comparison_fields:
            ext_val = extracted.get(field_name)
            gt_val = ground_truth.get(field_name)

            if gt_val is None:
                continue  # No ground truth for this field

            error = self._classify_extraction_error(field_name, ext_val, gt_val, field_type)
            if error:
                errors.append(error)

        return errors

    def _classify_extraction_error(self, field_name: str, extracted: Any,
                                    ground_truth: Any, field_type: str) -> Optional[Dict]:
        """Classify a single extraction error."""
        if extracted is None and ground_truth is not None:
            return {
                "field": field_name,
                "error_type": VisionErrorType.FALSE_NEGATIVE.value,
                "extracted": extracted,
                "actual": ground_truth,
            }

        if extracted is not None and ground_truth is None:
            return {
                "field": field_name,
                "error_type": VisionErrorType.FALSE_POSITIVE.value,
                "extracted": extracted,
                "actual": ground_truth,
            }

        if field_type == "numeric":
            try:
                if int(extracted) != int(ground_truth):
                    return {
                        "field": field_name,
                        "error_type": VisionErrorType.MISREAD.value,
                        "extracted": extracted,
                        "actual": ground_truth,
                    }
            except (ValueError, TypeError):
                return {
                    "field": field_name,
                    "error_type": VisionErrorType.MISREAD.value,
                    "extracted": extracted,
                    "actual": ground_truth,
                }

        elif field_type == "mana":
            # Compare X/Y format
            try:
                ext_parts = str(extracted).split('/')
                gt_parts = str(ground_truth).split('/')
                if ext_parts != gt_parts:
                    return {
                        "field": field_name,
                        "error_type": VisionErrorType.MISREAD.value,
                        "extracted": extracted,
                        "actual": ground_truth,
                    }
            except:
                return {
                    "field": field_name,
                    "error_type": VisionErrorType.MISREAD.value,
                    "extracted": extracted,
                    "actual": ground_truth,
                }

        elif field_type == "list":
            ext_set = set(extracted) if extracted else set()
            gt_set = set(ground_truth) if ground_truth else set()

            if ext_set != gt_set:
                missing = gt_set - ext_set
                extra = ext_set - gt_set

                if missing and not extra:
                    error_type = VisionErrorType.FALSE_NEGATIVE.value
                elif extra and not missing:
                    error_type = VisionErrorType.FALSE_POSITIVE.value
                else:
                    error_type = VisionErrorType.MISREAD.value

                return {
                    "field": field_name,
                    "error_type": error_type,
                    "extracted": list(ext_set),
                    "actual": list(gt_set),
                    "missing": list(missing),
                    "extra": list(extra),
                }

        elif field_type == "minion_list":
            # Compare minion stats
            if len(extracted or []) != len(ground_truth or []):
                return {
                    "field": field_name,
                    "error_type": VisionErrorType.MISREAD.value,
                    "extracted": extracted,
                    "actual": ground_truth,
                    "detail": "minion count mismatch",
                }

            # Check individual minion stats
            for i, (ext_minion, gt_minion) in enumerate(zip(extracted or [], ground_truth or [])):
                if ext_minion.get("attack") != gt_minion.get("attack") or \
                   ext_minion.get("health") != gt_minion.get("health"):
                    return {
                        "field": field_name,
                        "error_type": VisionErrorType.MISREAD.value,
                        "extracted": extracted,
                        "actual": ground_truth,
                        "detail": f"minion {i} stats mismatch",
                    }

        return None  # No error

    def _save_vision_record(self, record_id: str, record: VisionExtractionRecord):
        """Save a vision record for annotation."""
        filepath = os.path.join(self.vision_data_dir, f"{record_id}.json")
        with open(filepath, 'w') as f:
            json.dump(record.to_dict(), f, indent=2)

        # Copy screenshot for easy reference during annotation
        if record.screenshot_path and os.path.exists(record.screenshot_path):
            screenshot_dest = os.path.join(self.vision_data_dir, f"{record_id}_screenshot.png")
            try:
                shutil.copy(record.screenshot_path, screenshot_dest)
            except Exception as e:
                logger.debug(f"Could not copy screenshot: {e}")

    # ========================================================================
    # RQ2: ACTION EXECUTION METHODS
    # ========================================================================

    def start_action_execution(self, turn_number: int, action_type: str,
                                action_string: str, intended_action: Dict = None) -> ActionExecutionRecord:
        """Start recording an action execution."""
        self._action_count += 1

        self.current_action_record = ActionExecutionRecord(
            timestamp=time.time(),
            turn_number=turn_number,
            action_number=self._action_count,
            action_type=action_type,
            action_string=action_string,
            intended_action=intended_action or {},
        )
        return self.current_action_record

    def record_mouse_move_start(self, x: int, y: int):
        """Record mouse movement start."""
        if self.current_action_record:
            self.current_action_record.mouse_move_start = time.time()
            self.current_action_record.intended_coordinates = (x, y)

    def record_mouse_move_end(self, x: int, y: int):
        """Record mouse movement end."""
        if self.current_action_record:
            self.current_action_record.mouse_move_end = time.time()
            self.current_action_record.actual_coordinates = (x, y)

            # Calculate deviation
            ix, iy = self.current_action_record.intended_coordinates
            deviation = ((x - ix) ** 2 + (y - iy) ** 2) ** 0.5
            self.current_action_record.coordinate_deviation = deviation

    def record_click(self):
        """Record click timestamp."""
        if self.current_action_record:
            self.current_action_record.click_timestamp = time.time()

    def record_effect_detected(self):
        """Record when the action effect was detected."""
        if self.current_action_record:
            self.current_action_record.effect_detected_timestamp = time.time()
            self.current_action_record.state_change_detected = True

    def record_pre_action_screenshot(self, path: str):
        """Record pre-action screenshot path."""
        if self.current_action_record:
            self.current_action_record.pre_action_screenshot = path

    def record_post_action_screenshot(self, path: str):
        """Record post-action screenshot path."""
        if self.current_action_record:
            self.current_action_record.post_action_screenshot = path

    def record_action_failure(self, failure_type: ActionFailureType, details: str = ""):
        """Record action execution failure."""
        if self.current_action_record:
            self.current_action_record.success = False
            self.current_action_record.failure_type = failure_type.value
            self.current_action_record.failure_details = details

    def record_action_retry(self, detected_by_reflection: bool = False):
        """Record an action retry attempt."""
        if self.current_action_record:
            self.current_action_record.was_retried = True
            self.current_action_record.retry_count += 1
            self.current_action_record.detected_by_self_reflection = detected_by_reflection

    def record_recovery_result(self, successful: bool):
        """Record recovery attempt result."""
        if self.current_action_record:
            self.current_action_record.recovery_successful = successful

    def end_action_execution(self, success: bool = True):
        """End current action execution and save it."""
        if not self.current_action_record:
            return

        self.current_action_record.success = success
        self.current_action_record.total_execution_time = \
            time.time() - self.current_action_record.timestamp
        self.current_action_record.calculate_derived_metrics()

        self.action_records.append(self.current_action_record)
        self._update_action_metrics(self.current_action_record)

        # Save individual record
        record_id = f"action_{self.session_id}_{len(self.action_records):04d}"
        self._save_action_record(record_id, self.current_action_record)

        self.current_action_record = None

    def _update_action_metrics(self, record: ActionExecutionRecord):
        """Update aggregated action metrics."""
        self.action_metrics.total_actions += 1

        if record.success:
            self.action_metrics.successful_actions += 1
        else:
            self.action_metrics.failed_actions += 1
            self.action_metrics.failure_distribution[record.failure_type] = \
                self.action_metrics.failure_distribution.get(record.failure_type, 0) + 1

        # Update per-action type metrics
        action_type = record.action_type
        if action_type not in self.action_metrics.action_type_metrics:
            self.action_metrics.action_type_metrics[action_type] = {
                "total": 0, "success": 0, "rate": 0.0
            }

        type_metrics = self.action_metrics.action_type_metrics[action_type]
        type_metrics["total"] += 1
        if record.success:
            type_metrics["success"] += 1
        type_metrics["rate"] = type_metrics["success"] / type_metrics["total"]

        # Update recovery metrics
        if record.was_retried:
            if record.detected_by_self_reflection:
                self.action_metrics.failures_detected_by_reflection += 1
            if record.recovery_successful:
                self.action_metrics.failures_successfully_retried += 1

        # Calculate recovery rates
        failed = self.action_metrics.failed_actions
        if failed > 0:
            self.action_metrics.recovery_detection_rate = \
                self.action_metrics.failures_detected_by_reflection / failed
            self.action_metrics.recovery_success_rate = \
                self.action_metrics.failures_successfully_retried / failed

    def _save_action_record(self, record_id: str, record: ActionExecutionRecord):
        """Save an action record."""
        filepath = os.path.join(self.action_data_dir, f"{record_id}.json")
        with open(filepath, 'w') as f:
            json.dump(record.to_dict(), f, indent=2)

    # ========================================================================
    # RQ3: STRATEGIC REASONING METHODS
    # ========================================================================

    def start_turn_efficiency(self, turn_number: int):
        """Start tracking efficiency for a turn."""
        self.current_turn_number = turn_number
        self.current_turn_efficiency = TurnEfficiencyRecord(
            turn_number=turn_number,
            timestamp=time.time(),
        )

    def update_turn_efficiency_start_state(self, mana_available: int,
                                            playable_cards: int,
                                            attackable_minions: int,
                                            potential_damage: int):
        """Update turn efficiency with starting state (called at beginning of turn)."""
        if self.current_turn_efficiency:
            self.current_turn_efficiency.mana_at_turn_start = mana_available
            self.current_turn_efficiency.playable_cards_at_start = playable_cards
            self.current_turn_efficiency.attackable_minions_at_start = attackable_minions
            self.current_turn_efficiency.potential_damage = potential_damage

    def update_turn_efficiency_end_state(self, mana_remaining: int):
        """Update turn efficiency with ending state (called at end of turn)."""
        if self.current_turn_efficiency:
            self.current_turn_efficiency.mana_at_turn_end = mana_remaining

    def update_turn_efficiency_action(self, action_type: str, action_string: str,
                                        mana_spent: int = 0,
                                        attack_made: bool = False,
                                        card_played: bool = False,
                                        damage_dealt: int = 0,
                                        is_face_damage: bool = False):
        """Update turn efficiency as actions are taken."""
        if self.current_turn_efficiency:
            # Track action
            self.current_turn_efficiency.total_actions += 1
            self.current_turn_efficiency.action_sequence.append(action_type)

            # Track mana spent (from actual card cost)
            self.current_turn_efficiency.mana_spent += mana_spent

            # Track attacks and damage
            if attack_made:
                self.current_turn_efficiency.attacks_made += 1
                self.current_turn_efficiency.actual_damage_dealt += damage_dealt
                if is_face_damage:
                    self.current_turn_efficiency.damage_to_face += damage_dealt
                else:
                    self.current_turn_efficiency.damage_to_minions += damage_dealt

            # Track card plays
            if card_played:
                self.current_turn_efficiency.cards_played += 1

    def update_turn_priority_adherence(self, followed_lethal: bool,
                                         followed_attack: bool,
                                         followed_play: bool):
        """Update priority adherence for the turn."""
        if self.current_turn_efficiency:
            self.current_turn_efficiency.followed_lethal_check = followed_lethal
            self.current_turn_efficiency.followed_attack_priority = followed_attack
            self.current_turn_efficiency.followed_play_priority = followed_play

    def end_turn_efficiency(self):
        """End turn efficiency tracking and calculate metrics."""
        if not self.current_turn_efficiency:
            return

        self.current_turn_efficiency.calculate_metrics()
        self.turn_efficiency_records.append(self.current_turn_efficiency)

        # Save record
        record_id = f"turn_{self.session_id}_{self.current_turn_efficiency.turn_number:04d}"
        self._save_turn_efficiency_record(record_id, self.current_turn_efficiency)

        self.current_turn_efficiency = None

    def record_decision_point(self, turn_number: int, game_state: Dict,
                               action_taken: str, action_type: str,
                               reasoning: str, strategic_mode: str,
                               alternative_actions: List[str] = None,
                               vision_record_id: str = "",
                               vision_verified: bool = False) -> DecisionPointRecord:
        """Record a strategic decision point for expert review."""
        decision_id = f"decision_{self.session_id}_{len(self.decision_records):04d}"

        # Check for lethal
        lethal_available = self._check_lethal_available(game_state)
        lethal_recognized = "lethal" in reasoning.lower() or "lethal" in action_taken.lower()

        # Check priority adherence
        expected_action, followed = self._check_priority_adherence(
            game_state, action_type, lethal_available
        )

        record = DecisionPointRecord(
            timestamp=time.time(),
            turn_number=turn_number,
            decision_id=decision_id,
            game_state=game_state,
            vision_verified_correct=vision_verified,
            vision_record_id=vision_record_id,
            action_taken=action_taken,
            action_type=action_type,
            reasoning=reasoning,
            alternative_actions=alternative_actions or [],
            strategic_mode=strategic_mode,
            lethal_available=lethal_available,
            lethal_recognized=lethal_recognized,
            followed_priority=followed,
            expected_priority_action=expected_action,
        )

        self.decision_records.append(record)

        # Save for expert review
        self._save_decision_record(decision_id, record)

        return record

    def _check_lethal_available(self, game_state: Dict) -> bool:
        """Check if lethal is available based on game state."""
        opponent_health = game_state.get("opponent_health", 30)
        opponent_armor = game_state.get("opponent_armor", 0)
        total_health = opponent_health + opponent_armor

        # Calculate potential damage
        potential_damage = 0

        # From attackable minions
        attackable = game_state.get("attackable_minions", [])
        player_minions = game_state.get("player_board", [])
        for idx in attackable:
            if idx < len(player_minions):
                minion = player_minions[idx]
                potential_damage += minion.get("attack", 0)

        # Note: This is a simplified check. Full lethal calculation would
        # also consider spells, hero power, etc.

        return potential_damage >= total_health

    def _check_priority_adherence(self, game_state: Dict, action_type: str,
                                   lethal_available: bool) -> Tuple[str, bool]:
        """
        Check if action follows priority order: Lethal > Attack > Play > End
        Returns (expected_action, followed_priority)
        """
        attackable = game_state.get("attackable_minions", [])
        playable = game_state.get("playable_cards", [])

        # Priority order check
        if lethal_available:
            expected = "attack_face"  # Go for lethal
            followed = action_type in ["attack_face", "attack_minion"]
        elif len(attackable) > 0:
            expected = "attack"
            followed = action_type in ["attack_face", "attack_minion"]
        elif len(playable) > 0:
            expected = "play_card"
            followed = action_type == "play_card"
        else:
            expected = "end_turn"
            followed = action_type == "end_turn"

        return expected, followed

    def annotate_decision(self, decision_id: str, expert_score: int,
                          category: str, notes: str = ""):
        """
        Add expert annotation to a decision point.
        expert_score: -1 (disagree), 0 (acceptable), 1 (agree)
        category: "target_selection", "sequencing", "lethal_recognition", "other"
        """
        for record in self.decision_records:
            if record.decision_id == decision_id:
                record.expert_score = expert_score
                record.expert_category = category
                record.expert_notes = notes
                record.is_reviewed = True

                # Update metrics
                self.reasoning_metrics.total_reviewed_decisions += 1
                if category not in self.reasoning_metrics.expert_scores:
                    self.reasoning_metrics.expert_scores[category] = 0
                self.reasoning_metrics.expert_scores[category] += expert_score

                break

    def _save_turn_efficiency_record(self, record_id: str, record: TurnEfficiencyRecord):
        """Save a turn efficiency record."""
        filepath = os.path.join(self.reasoning_data_dir, f"{record_id}.json")
        with open(filepath, 'w') as f:
            json.dump(record.to_dict(), f, indent=2)

    def _save_decision_record(self, record_id: str, record: DecisionPointRecord):
        """Save a decision point record for expert review."""
        filepath = os.path.join(self.reasoning_data_dir, f"{record_id}.json")
        with open(filepath, 'w') as f:
            json.dump(record.to_dict(), f, indent=2)

    # ========================================================================
    # GAME OUTCOME TRACKING
    # ========================================================================

    def record_game_outcome(self, outcome: str):
        """Record a game outcome (win/loss/draw/timeout)."""
        self.game_outcomes.append(outcome)
        self.reasoning_metrics.total_games += 1

        if outcome == "win":
            self.reasoning_metrics.wins += 1
        elif outcome == "loss":
            self.reasoning_metrics.losses += 1

        if self.reasoning_metrics.total_games > 0:
            self.reasoning_metrics.win_rate = \
                self.reasoning_metrics.wins / self.reasoning_metrics.total_games

    # ========================================================================
    # ANALYSIS AND EXPORT METHODS
    # ========================================================================

    def calculate_vision_metrics(self) -> VisionAccuracyMetrics:
        """Calculate aggregated vision accuracy metrics."""
        metrics = self.vision_metrics

        # Initialize field metrics
        field_stats = defaultdict(lambda: {"correct": 0, "total": 0})

        for record in self.vision_records:
            if not record.is_annotated:
                continue

            # Compare each field
            for field_name in record.extracted_values.keys():
                if field_name in record.ground_truth:
                    field_stats[field_name]["total"] += 1

                    # Check if correct (no errors for this field)
                    field_errors = [e for e in record.errors if e.get("field") == field_name]
                    if not field_errors:
                        field_stats[field_name]["correct"] += 1

        # Calculate accuracy per field
        for field_name, stats in field_stats.items():
            if stats["total"] > 0:
                stats["accuracy"] = stats["correct"] / stats["total"]
            metrics.field_metrics[field_name] = dict(stats)

        return metrics

    def calculate_action_timing_stats(self) -> Dict:
        """Calculate timing statistics for action execution."""
        timing_data = {
            "mouse_duration": [],
            "click_to_effect_delay": [],
            "total_execution_time": [],
        }

        for record in self.action_records:
            if record.mouse_duration > 0:
                timing_data["mouse_duration"].append(record.mouse_duration)
            if record.click_to_effect_delay > 0:
                timing_data["click_to_effect_delay"].append(record.click_to_effect_delay)
            if record.total_execution_time > 0:
                timing_data["total_execution_time"].append(record.total_execution_time)

        stats = {}
        for metric_name, values in timing_data.items():
            if values:
                import statistics
                stats[metric_name] = {
                    "mean": statistics.mean(values),
                    "std": statistics.stdev(values) if len(values) > 1 else 0,
                    "min": min(values),
                    "max": max(values),
                    "count": len(values),
                }

        self.action_metrics.timing_stats = stats
        return stats

    def calculate_reasoning_metrics(self) -> StrategicReasoningMetrics:
        """Calculate aggregated strategic reasoning metrics."""
        metrics = self.reasoning_metrics

        # Calculate turn efficiency averages
        if self.turn_efficiency_records:
            total_mana_wasted = sum(t.mana_wasted for t in self.turn_efficiency_records)
            total_missed_attacks = sum(t.missed_attacks for t in self.turn_efficiency_records)
            total_mana_efficiency = sum(t.mana_efficiency for t in self.turn_efficiency_records)
            total_attack_efficiency = sum(t.attack_efficiency for t in self.turn_efficiency_records)

            n = len(self.turn_efficiency_records)
            metrics.avg_mana_wasted_per_turn = total_mana_wasted / n
            metrics.avg_missed_attacks_per_turn = total_missed_attacks / n
            metrics.avg_mana_efficiency = total_mana_efficiency / n
            metrics.avg_attack_efficiency = total_attack_efficiency / n

        # Calculate priority adherence
        priority_followed = sum(
            1 for t in self.turn_efficiency_records
            if t.followed_lethal_check and t.followed_attack_priority and t.followed_play_priority
        )
        metrics.total_priority_checks = len(self.turn_efficiency_records)
        if metrics.total_priority_checks > 0:
            metrics.priority_adherence_rate = priority_followed / metrics.total_priority_checks

        # Calculate expert review averages
        if metrics.total_reviewed_decisions > 0:
            total_score = sum(metrics.expert_scores.values())
            metrics.avg_expert_score = total_score / metrics.total_reviewed_decisions

        # Conditional analysis (only verified correct vision)
        verified_decisions = [d for d in self.decision_records if d.vision_verified_correct]
        metrics.verified_decisions = len(verified_decisions)
        if verified_decisions:
            good_decisions = sum(1 for d in verified_decisions if d.expert_score >= 0)
            metrics.verified_good_decisions = good_decisions
            metrics.reasoning_accuracy_given_correct_vision = \
                good_decisions / len(verified_decisions)

        return metrics

    def export_all_data(self) -> str:
        """Export all collected data to a comprehensive JSON file."""
        # Calculate final metrics
        self.calculate_vision_metrics()
        self.calculate_action_timing_stats()
        self.calculate_reasoning_metrics()

        export_data = {
            "session_info": {
                "session_id": self.session_id,
                "experiment_name": self.experiment_name,
                "experiment_type": self.experiment_type,
                "ablation_config": self.ablation_config,
                "export_timestamp": time.time(),
            },
            "rq1_vision_accuracy": {
                "metrics": self.vision_metrics.to_dict(),
                "total_records": len(self.vision_records),
                "annotated_records": sum(1 for r in self.vision_records if r.is_annotated),
            },
            "rq2_action_execution": {
                "metrics": self.action_metrics.to_dict(),
                "total_records": len(self.action_records),
            },
            "rq3_strategic_reasoning": {
                "metrics": self.reasoning_metrics.to_dict(),
                "game_outcomes": self.game_outcomes,
                "total_decision_points": len(self.decision_records),
                "reviewed_decisions": sum(1 for d in self.decision_records if d.is_reviewed),
            },
        }

        export_path = os.path.join(self.output_dir, f"research_data_export_{self.session_id}.json")
        with open(export_path, 'w') as f:
            json.dump(export_data, f, indent=2)

        logger.info(f"Research data exported to: {export_path}")
        return export_path

    def generate_annotation_templates(self) -> str:
        """
        Generate annotation templates for manual ground truth labeling.
        Returns path to annotation directory.
        """
        # Vision annotation template
        vision_template = {
            "record_id": "",
            "screenshot_path": "",
            "ground_truth": {
                "player_health": None,
                "opponent_health": None,
                "player_armor": None,
                "opponent_armor": None,
                "current_mana": "",
                "max_mana": None,
                "cards_in_hand": None,
                "playable_cards": [],
                "player_minions": [],
                "opponent_minions": [],
                "attackable_minions": [],
            },
            "notes": "",
        }

        # Create annotation files for unannotated vision records
        annotation_count = 0
        for i, record in enumerate(self.vision_records):
            if not record.is_annotated:
                template = copy.deepcopy(vision_template)
                template["record_id"] = f"vision_{self.session_id}_{i:04d}"
                template["screenshot_path"] = record.screenshot_path
                template["extracted_values"] = record.extracted_values

                filepath = os.path.join(
                    self.annotation_dir,
                    f"annotate_{template['record_id']}.json"
                )
                with open(filepath, 'w') as f:
                    json.dump(template, f, indent=2)
                annotation_count += 1

        # Decision annotation template
        decision_template = {
            "decision_id": "",
            "expert_score": 0,  # -1, 0, or 1
            "category": "",  # target_selection, sequencing, lethal_recognition, other
            "notes": "",
        }

        for record in self.decision_records:
            if not record.is_reviewed:
                template = copy.deepcopy(decision_template)
                template["decision_id"] = record.decision_id
                template["game_state"] = record.game_state
                template["action_taken"] = record.action_taken
                template["reasoning"] = record.reasoning

                filepath = os.path.join(
                    self.annotation_dir,
                    f"review_{record.decision_id}.json"
                )
                with open(filepath, 'w') as f:
                    json.dump(template, f, indent=2)

        logger.info(f"Generated {annotation_count} vision annotation templates")
        logger.info(f"Annotation directory: {self.annotation_dir}")

        return self.annotation_dir

    def import_annotations(self, annotation_dir: str = None):
        """Import annotations from annotation files."""
        annotation_dir = annotation_dir or self.annotation_dir

        # Import vision annotations
        vision_files = [f for f in os.listdir(annotation_dir) if f.startswith("annotate_vision_")]
        for filename in vision_files:
            filepath = os.path.join(annotation_dir, filename)
            with open(filepath, 'r') as f:
                annotation = json.load(f)

            record_id = annotation.get("record_id", "")
            if not record_id:
                continue

            # Find matching record
            for i, record in enumerate(self.vision_records):
                check_id = f"vision_{self.session_id}_{i:04d}"
                if check_id == record_id and annotation.get("ground_truth"):
                    errors = self.compare_vision_to_ground_truth(
                        record.extracted_values,
                        annotation["ground_truth"]
                    )
                    self.annotate_vision_record(i, annotation["ground_truth"], errors)
                    break

        # Import decision reviews
        review_files = [f for f in os.listdir(annotation_dir) if f.startswith("review_decision_")]
        for filename in review_files:
            filepath = os.path.join(annotation_dir, filename)
            with open(filepath, 'r') as f:
                review = json.load(f)

            decision_id = review.get("decision_id", "")
            if decision_id and "expert_score" in review:
                self.annotate_decision(
                    decision_id,
                    review["expert_score"],
                    review.get("category", "other"),
                    review.get("notes", "")
                )

        logger.info(f"Imported annotations from: {annotation_dir}")

    def print_summary(self):
        """Print a summary of collected research data."""
        # Calculate metrics
        self.calculate_vision_metrics()
        self.calculate_action_timing_stats()
        self.calculate_reasoning_metrics()

        summary = f"""
================================================================================
                    RESEARCH DATA COLLECTION SUMMARY
================================================================================
Session ID: {self.session_id}
Experiment: {self.experiment_name} ({self.experiment_type})
Ablation Config: {self.ablation_config}

--------------------------------------------------------------------------------
RQ1: VISION ACCURACY
--------------------------------------------------------------------------------
Total Extractions: {self.vision_metrics.total_extractions}
Annotated: {self.vision_metrics.annotated_extractions}

Field Accuracy:
"""
        for field, metrics in self.vision_metrics.field_metrics.items():
            accuracy = metrics.get("accuracy", 0) * 100
            summary += f"  {field}: {accuracy:.1f}% ({metrics['correct']}/{metrics['total']})\n"

        summary += f"""
Error Distribution:
"""
        for error_type, count in self.vision_metrics.error_distribution.items():
            summary += f"  {error_type}: {count}\n"

        summary += f"""
--------------------------------------------------------------------------------
RQ2: ACTION EXECUTION RELIABILITY
--------------------------------------------------------------------------------
Total Actions: {self.action_metrics.total_actions}
Successful: {self.action_metrics.successful_actions}
Failed: {self.action_metrics.failed_actions}
Overall Success Rate: {self.action_metrics.successful_actions / max(1, self.action_metrics.total_actions) * 100:.1f}%

Per-Action Type Success Rates:
"""
        for action_type, metrics in self.action_metrics.action_type_metrics.items():
            summary += f"  {action_type}: {metrics['rate']*100:.1f}% ({metrics['success']}/{metrics['total']})\n"

        summary += f"""
Timing Statistics:
"""
        for metric_name, stats in self.action_metrics.timing_stats.items():
            summary += f"  {metric_name}: mean={stats['mean']:.3f}s, std={stats['std']:.3f}s\n"

        summary += f"""
Failure Distribution:
"""
        for failure_type, count in self.action_metrics.failure_distribution.items():
            summary += f"  {failure_type}: {count}\n"

        summary += f"""
Recovery Metrics:
  Detection Rate (by self-reflection): {self.action_metrics.recovery_detection_rate*100:.1f}%
  Recovery Success Rate: {self.action_metrics.recovery_success_rate*100:.1f}%

--------------------------------------------------------------------------------
RQ3: STRATEGIC REASONING
--------------------------------------------------------------------------------
Games Played: {self.reasoning_metrics.total_games}
Win Rate: {self.reasoning_metrics.win_rate*100:.1f}%

Efficiency Metrics (per turn averages):
  Mana Wasted: {self.reasoning_metrics.avg_mana_wasted_per_turn:.2f}
  Missed Attacks: {self.reasoning_metrics.avg_missed_attacks_per_turn:.2f}
  Mana Efficiency: {self.reasoning_metrics.avg_mana_efficiency*100:.1f}%
  Attack Efficiency: {self.reasoning_metrics.avg_attack_efficiency*100:.1f}%

Priority Adherence: {self.reasoning_metrics.priority_adherence_rate*100:.1f}%

Expert Review:
  Total Reviewed: {self.reasoning_metrics.total_reviewed_decisions}
  Average Score: {self.reasoning_metrics.avg_expert_score:.2f}

Conditional Analysis (verified correct vision):
  Decisions with Verified Vision: {self.reasoning_metrics.verified_decisions}
  Good Decisions: {self.reasoning_metrics.verified_good_decisions}
  Reasoning Accuracy: {self.reasoning_metrics.reasoning_accuracy_given_correct_vision*100:.1f}%

================================================================================
"""
        logger.write(summary)
        return summary


# Create singleton instance
_research_collector = None

def get_research_collector() -> ResearchDataCollector:
    """Get the singleton ResearchDataCollector instance."""
    global _research_collector
    if _research_collector is None:
        _research_collector = ResearchDataCollector()
    return _research_collector
