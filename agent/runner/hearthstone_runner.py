import os
import atexit
from typing import Dict, Any

from agent.utils.dict_utils import kget
from agent.utils.string_utils import replace_unsupported_chars
from agent import constants
from agent.log import Logger
from agent.config import Config
from agent.memory import LocalMemory
from agent.provider.llm.llm_factory import LLMFactory
from agent.provider.module.turn_detector import TurnDetector
from agent.environment.skill_registry_factory import SkillRegistryFactory
from agent.environment.ui_control_factory import UIControlFactory
from agent.gameio.io_env import IOEnvironment
from agent.gameio.game_manager import GameManager
from agent.provider import VideoRecordProvider
from agent.provider import VideoClipProvider
from agent.provider import AugmentProvider
from agent.provider import InformationGatheringPreprocessProvider
from agent.provider import InformationGatheringProvider
from agent.provider import InformationGatheringPostprocessProvider
from agent.provider import SelfReflectionPreprocessProvider
from agent.provider import SelfReflectionProvider
from agent.provider import SelfReflectionPostprocessProvider
from agent.provider import TaskInferencePreprocessProvider
from agent.provider import TaskInferenceProvider
from agent.provider import TaskInferencePostprocessProvider
from agent.provider import ActionPlanningPreprocessProvider
from agent.provider import ActionPlanningProvider
from agent.provider import ActionPlanningPostprocessProvider
from agent.provider import SkillExecuteProvider
from agent.provider import SkillCurationProvider

from scripts.log_processor import process_log_messages

from agent.provider.module.information_gathering import HearthstoneInformationGatheringProvider
from agent.provider.module.strategic_planning import HearthstoneStrategicPlanningProvider
from agent.provider.module.performance_metrics import PerformanceMetrics
from agent.provider.module.game_data_collector import GameDataCollector
from agent.provider.module.research_data_collector import get_research_collector, ActionType

config = Config()
logger = Logger()
io_env = IOEnvironment()


class PipelineRunner():

    def __init__(self,
                 llm_provider_config_path: str,
                 embed_provider_config_path: str,
                 task_description: str,
                 use_self_reflection: bool = False,
                 use_task_inference: bool = False,
                 use_strategic_planning: bool = True,
                 use_strategic_prompts: bool = True,
                 experiment_config: Any = None,
                 vision_llm_provider_config_path: str = None):
        """
        Initialize PipelineRunner.

        Args:
            llm_provider_config_path: Config for decision-making LLM (action planning, strategic planning)
            embed_provider_config_path: Config for embeddings
            task_description: Task description for the agent
            use_self_reflection: Enable self-reflection module
            use_task_inference: Enable task inference module
            use_strategic_planning: Enable strategic planning module
            use_strategic_prompts: Use strategic prompts in action planning
            experiment_config: Experiment configuration object
            vision_llm_provider_config_path: Config for vision LLM (card analysis, information gathering).
                                            If None, uses llm_provider_config_path for both.
        """
        self.llm_provider_config_path = llm_provider_config_path
        self.embed_provider_config_path = embed_provider_config_path
        # Use separate vision LLM if provided, otherwise use the main LLM
        self.vision_llm_provider_config_path = vision_llm_provider_config_path or llm_provider_config_path

        self.task_description = task_description
        self.use_self_reflection = use_self_reflection
        self.use_task_inference = use_task_inference
        self.use_strategic_planning = use_strategic_planning
        self.use_strategic_prompts = use_strategic_prompts
        self.experiment_config = experiment_config

        # Init internal params
        self.set_internal_params()


    def set_internal_params(self, *args, **kwargs):
        self.provider_configs = config.provider_configs

        # Init LLM and embedding provider(s)
        lf = LLMFactory()

        # Decision-making LLM (for action planning, strategic planning)
        self.llm_provider, self.embed_provider = lf.create(self.llm_provider_config_path, self.embed_provider_config_path)

        # Vision LLM (for card analysis, information gathering)
        if self.vision_llm_provider_config_path != self.llm_provider_config_path:
            self.vision_llm_provider, _ = lf.create(self.vision_llm_provider_config_path, self.embed_provider_config_path)
            logger.info(f"Using separate vision LLM: {self.vision_llm_provider_config_path}")
            logger.info(f"Using decision LLM: {self.llm_provider_config_path}")
        else:
            self.vision_llm_provider = self.llm_provider
            logger.info(f"Using same LLM for vision and decisions: {self.llm_provider_config_path}")

        srf = SkillRegistryFactory()
        srf.register_builder(config.env_short_name, config.skill_registry_name)
        self.skill_registry = srf.create(config.env_short_name, skill_configs=config.skill_configs, embedding_provider=self.embed_provider)

        ucf = UIControlFactory()
        ucf.register_builder(config.env_short_name, config.ui_control_name)
        self.env_ui_control = ucf.create(config.env_short_name)

        # Init game manager
        self.gm = GameManager(env_name=config.env_name,
                              embedding_provider=self.embed_provider,
                              llm_provider=self.llm_provider,
                              skill_registry=self.skill_registry,
                              ui_control=self.env_ui_control,
                              )

        self.memory = LocalMemory()
        self.video_recorder = VideoRecordProvider()

        # Init skill library
        skills = self.gm.retrieve_skills(query_task=self.task_description,
                                         skill_num=config.skill_configs[constants.SKILL_CONFIG_MAX_COUNT],
                                         screen_type=constants.GENERAL_GAME_INTERFACE)

        self.skill_library = self.gm.get_skill_information(skills,
                                                           config.skill_library_with_code)

        # Init video provider
        self.video_clip = VideoClipProvider(gm=self.gm)

        # Init augment providers
        self.augment = AugmentProvider()
        
        #Init turn detector
        self.turn_detector = TurnDetector(self.env_ui_control)

        # Init module providers
        self.information_gathering_preprocess = InformationGatheringPreprocessProvider(
            gm=self.gm,
            use_screenshot_augmented=True,
            task_description=self.task_description,
        )

        # Get ablation flags from experiment config
        use_region_based = True
        use_card_hover = True
        if self.experiment_config:
            use_region_based = getattr(self.experiment_config, 'use_region_based_extraction', True)
            use_card_hover = getattr(self.experiment_config, 'use_card_hover', True)

        # Information gathering: board analysis uses test LLM, card analysis uses GPT-4o
        self.information_gathering = HearthstoneInformationGatheringProvider(
            llm_provider=self.llm_provider,  # Test LLM for board/game state analysis
            card_llm_provider=self.vision_llm_provider,  # GPT-4o for individual card analysis
            gm=self.gm,
            use_region_based_extraction=use_region_based,
            use_card_hover=use_card_hover,
            **self.provider_configs.information_gathering_provider
        )

        self.information_gathering_postprocess = InformationGatheringPostprocessProvider()

        # Init strategic planning provider
        self.strategic_planning = HearthstoneStrategicPlanningProvider(
            llm_provider=self.llm_provider
        )

        self.self_reflection_preprocess = SelfReflectionPreprocessProvider(
            gm=self.gm,
            use_screenshot_augmented=True,
        )

        self.self_reflection = SelfReflectionProvider(
            llm_provider=self.llm_provider,
            gm=self.gm,
            **self.provider_configs.self_reflection_provider
        )

        self.self_reflection_postprocess = SelfReflectionPostprocessProvider()

        self.task_inference_preprocess = TaskInferencePreprocessProvider(
            gm=self.gm,
            use_screenshot_augmented=True,
        )

        self.task_inference = TaskInferenceProvider(
            llm_provider=self.llm_provider,
            gm=self.gm,
            **self.provider_configs.task_inference_provider
        )

        self.task_inference_postprocess = TaskInferencePostprocessProvider()

        self.action_planning_preprocess = ActionPlanningPreprocessProvider(
            gm=self.gm,
            use_screenshot_augmented=True,
        )

        self.action_planning = ActionPlanningProvider(
            llm_provider=self.llm_provider,
            gm=self.gm,
            **self.provider_configs.action_planning_provider
        )

        self.action_planning_postprocess = ActionPlanningPostprocessProvider()

        self.skill_curation = SkillCurationProvider(gm=self.gm)

        # Init skill execute provider
        self.skill_execute = SkillExecuteProvider(gm=self.gm)

        # Init checkpoint path
        self.checkpoint_path = os.path.join(config.work_dir, 'checkpoints')
        os.makedirs(self.checkpoint_path, exist_ok=True)

        # Init performance metrics tracker
        self.metrics = PerformanceMetrics()

        # Init comprehensive data collector
        self.data_collector = GameDataCollector()

        # Init research data collector for RQ1/RQ2/RQ3
        self.research_collector = get_research_collector()

        # Get experiment info for data collector
        exp_name = ""
        exp_type = ""
        llm_model = ""
        ablation_config = {}
        if self.experiment_config:
            exp_name = getattr(self.experiment_config, 'experiment_name', '')
            exp_type = getattr(self.experiment_config, 'experiment_type', '')
            if hasattr(exp_type, 'value'):
                exp_type = exp_type.value
            llm_model = getattr(self.experiment_config, 'llm_model_id', '')
            # Build ablation config from experiment settings
            ablation_config = {
                "region_based": getattr(self.experiment_config, 'use_region_based_extraction', True),
                "with_hover": getattr(self.experiment_config, 'use_card_hover', True),
                "use_strategic_planning": self.use_strategic_planning,
                "use_self_reflection": self.use_self_reflection,
                "llm_model": llm_model,
            }

        # Configure research collector
        self.research_collector.set_experiment_config(exp_name, exp_type, ablation_config)

    def cleanup_vision_processor(self):
        """Clean up vision processor resources"""
        if hasattr(self, 'information_gathering') and hasattr(self.information_gathering, 'vision_processor'):
            self.information_gathering.vision_processor.cleanup()
            logger.write("Vision processor cleanup completed")
    
    def pipeline_shutdown(self, game_outcome: str = "unknown"):

        # End game metrics tracking
        if hasattr(self, 'metrics') and self.metrics.current_game:
            self.metrics.end_game(game_outcome)

        # End data collection
        if hasattr(self, 'data_collector') and self.data_collector.current_game:
            self.data_collector.end_game(game_outcome)

        # End research data collection (RQ1/RQ2/RQ3)
        if hasattr(self, 'research_collector'):
            # Record game outcome for RQ3
            self.research_collector.record_game_outcome(game_outcome)

            # Finalize current turn efficiency if in progress
            if self.research_collector.current_turn_efficiency:
                self.research_collector.end_turn_efficiency()

            # Export all research data
            self.research_collector.export_all_data()

            # Generate annotation templates for manual review
            self.research_collector.generate_annotation_templates()

            # Print research summary
            self.research_collector.print_summary()

        self.cleanup_vision_processor()

        self.gm.cleanup_io()
        self.video_recorder.finish_capture()

        log = process_log_messages(config.work_dir)

        with open(config.work_dir + '/logs/log.md', 'w') as f:
            log = replace_unsupported_chars(log)
            f.write(log)

        logger.write('>>> Markdown generated.')
        logger.write('>>> Bye.')


    def run(self):

        # 1. Initiate the parameters
        success = False
        game_outcome = "unknown"
        init_params = {
            "task_description": self.task_description,
            "skill_library": self.skill_library,
            "cards_in_hand": "",
            "current_mana": "",
            "playable_cards": "",
            "board_state": "",
        }

        self.memory.update_info_history(init_params)

        # 2. Switch to game
        self.gm.switch_to_game()

        # 3. Start video recording
        self.video_recorder.start_capture()

        # 4. Initiate screen shot path and video clip path
        self.video_clip(init = True)

        # 5 Augment the screen shot
        self.augment()

        # 6. Start the pipeline
        step = 0
        turn_number = 0
        consecutive_end_turns = 0  # Track how many times we just end turn

        # Start game metrics tracking
        self.metrics.start_game()

        # Start comprehensive data collection
        exp_name = ""
        exp_type = ""
        llm_model = ""
        if self.experiment_config:
            exp_name = getattr(self.experiment_config, 'experiment_name', '')
            exp_type = getattr(self.experiment_config, 'experiment_type', '')
            if hasattr(exp_type, 'value'):
                exp_type = exp_type.value
            llm_model = getattr(self.experiment_config, 'llm_model_id', '')
        self.data_collector.start_game(exp_name, exp_type, llm_model)

        while not success:
            try:
                # Wait for player's turn before starting
                turn_state = self.turn_detector.wait_for_player_turn()

                if turn_state == 'timeout':
                    logger.error("Timeout waiting for turn, exiting")
                    game_outcome = "timeout"
                    break

                # Special handling if button is already green
                if turn_state == 'player_ready_to_end':
                    logger.write("Turn button is green - no actions available, ending turn")
                    self.gm.execute_actions(["end_turn()"])
                    consecutive_end_turns += 1

                    if consecutive_end_turns > 3:
                        logger.warn("Multiple consecutive end turns, checking game state")
                        # Likely game ended - try to detect outcome
                        game_outcome = self._detect_game_outcome()
                        if game_outcome in ["win", "loss"]:
                            logger.write(f"Game outcome detected: {game_outcome}")
                            break

                    continue

                # Reset counter if we can take actions
                consecutive_end_turns = 0

                # Start new turn metrics
                turn_number += 1
                self.metrics.start_turn(turn_number)

                # Start turn data collection
                self.data_collector.start_turn(turn_number)

                # Start RQ3 turn efficiency tracking
                self.research_collector.start_turn_efficiency(turn_number)

                # Take a fresh screenshot for this turn
                screenshot_path = self.gm.capture_screen()
                self.memory.update_info_history({constants.IMAGES_MEM_BUCKET: screenshot_path})

                # 7.1. Information gathering
                self.metrics.start_decision_cycle()

                # Start RQ1 vision extraction recording
                self.research_collector.start_vision_extraction(
                    turn_number=turn_number,
                    screenshot_path=screenshot_path,
                    session_dir=config.work_dir
                )

                self.run_information_gathering()

                # Update turn metrics with gathered information
                self._update_turn_metrics_from_info()

                # End RQ1 vision extraction
                self.research_collector.end_vision_extraction()

                # Check for game outcome based on health
                outcome = self._check_health_for_outcome()
                if outcome:
                    game_outcome = outcome
                    self.metrics.end_decision_cycle("game_end_detected", "game_end")
                    break

                self.metrics.end_decision_cycle("information_gathered", "info_gathering")

                # 7.2. Strategic planning (can be disabled for ablation)
                if self.use_strategic_planning:
                    self.metrics.start_decision_cycle()
                    self.run_strategic_planning()
                    self._update_turn_strategy()
                    self.metrics.end_decision_cycle("strategy_planned", "strategic_planning")
                else:
                    # Provide default/neutral strategic context for ablation
                    self._set_neutral_strategy()
                    logger.info("[ABLATION] Strategic planning disabled - using neutral strategy")

                # 7.3. Self reflection (can be disabled for ablation)
                if self.use_self_reflection:
                    self.metrics.start_decision_cycle()
                    self.run_self_reflection()
                    self.metrics.end_decision_cycle("self_reflected", "self_reflection")
                else:
                    logger.info("[ABLATION] Self-reflection disabled - skipping")

                # 7.4. Task inference
                self.metrics.start_decision_cycle()
                self.run_task_inference()
                self.metrics.end_decision_cycle("task_inferred", "task_inference")

                # 7.5. Skill curation
                self.run_skill_curation()

                # 7.6. Action planning (uses strategic context)
                self.metrics.start_decision_cycle()
                self.run_action_planning()

                # Track action taken and update metrics
                action_taken = self._get_last_action()
                action_type = self._classify_action(action_taken)
                self._update_metrics_for_action(action_type)
                self.metrics.end_decision_cycle(action_taken, action_type)

                # Check if turn ended
                if action_type == "end_turn":
                    self._finalize_turn_metrics()

                step += 1

                if step % config.checkpoint_interval == 0:
                    checkpoint_path = os.path.join(self.checkpoint_path, 'checkpoint_{:06d}.json'.format(step))
                    self.memory.save(checkpoint_path)

                if step > config.max_turn_count:
                    logger.write('Max steps reached, exiting.')
                    game_outcome = "max_steps"
                    break

            except KeyboardInterrupt:
                logger.write('KeyboardInterrupt Ctrl+C detected, exiting.')
                game_outcome = "interrupted"
                self.pipeline_shutdown(game_outcome)
                break

        self.pipeline_shutdown(game_outcome)

    def _update_turn_metrics_from_info(self):
        """Update turn metrics from information gathering results."""
        try:
            # Get info from memory
            info_history = self.memory.get_recent_history("vision_summary", k=1)
            if not info_history:
                return

            info = info_history[0] if isinstance(info_history, list) else info_history

            # Parse mana
            mana_str = info.get("current_mana", "0/0") if isinstance(info, dict) else "0/0"
            current_mana = 0
            max_mana = 0
            try:
                parts = mana_str.split('/')
                current_mana = int(parts[0])
                max_mana = int(parts[1]) if len(parts) > 1 else current_mana
                self.metrics.update_turn_mana(current_mana)
            except:
                pass

            # Parse cards
            cards_str = info.get("cards_in_hand", "") if isinstance(info, dict) else ""
            playable_str = info.get("playable_cards", "") if isinstance(info, dict) else ""
            card_count = 0
            playable_indices = []
            try:
                # Count cards - look for "Number of cards: X" or count lines
                if "Number of cards:" in cards_str:
                    card_count = int(cards_str.split("Number of cards:")[1].split()[0])
                playable_count = playable_str.count(",") + 1 if playable_str and "none" not in playable_str.lower() else 0
                self.metrics.update_turn_cards(card_count, playable_count)

                # Parse playable card indices
                if playable_str and "none" not in playable_str.lower():
                    import re
                    playable_indices = [int(x) for x in re.findall(r'\d+', playable_str)]
            except:
                pass

            # Get health values
            player_health = self.memory.get_recent_history("player_health", k=1)
            opponent_health = self.memory.get_recent_history("opponent_health", k=1)
            ph = 30
            oh = 30
            if player_health and opponent_health:
                try:
                    ph = int(player_health[0]) if isinstance(player_health, list) else int(player_health)
                    oh = int(opponent_health[0]) if isinstance(opponent_health, list) else int(opponent_health)
                    self.metrics.update_turn_health(ph, oh, is_start=True)
                except:
                    pass

            # Get attackable minions count and parse minion info
            attackable = info.get("attackable_minions", "") if isinstance(info, dict) else ""
            attackable_indices = []
            try:
                if attackable and "none" not in attackable.lower():
                    import re
                    attackable_indices = [int(x) for x in re.findall(r'\d+', attackable)]
                    attack_count = len(attackable_indices)
                    self.metrics.update_turn_attacks(attack_count)
            except:
                pass

            # Get minion info from memory
            friendly_minions = []
            enemy_minions = []
            try:
                board_state = self.memory.get_recent_history("board_state", k=1)
                if board_state:
                    bs = board_state[0] if isinstance(board_state, list) else board_state
                    if isinstance(bs, dict):
                        # Parse minions with attack values
                        friendly_str = bs.get("player_minions", "")
                        enemy_str = bs.get("opponent_minions", "")
                        friendly_minions = self._parse_minion_string(friendly_str)
                        enemy_minions = self._parse_minion_string(enemy_str)
            except:
                pass

            # RQ1: Record vision extraction values
            if hasattr(self, 'research_collector') and self.research_collector.current_vision_record:
                self.research_collector.record_vision_extraction("player_health", ph)
                self.research_collector.record_vision_extraction("opponent_health", oh)
                self.research_collector.record_vision_extraction("current_mana", mana_str)
                self.research_collector.record_vision_extraction("cards_in_hand", card_count)
                self.research_collector.record_vision_extraction("playable_cards", playable_indices)
                self.research_collector.record_vision_extraction("attackable_minions", attackable_indices)
                self.research_collector.record_vision_extraction("player_minions", friendly_minions)
                self.research_collector.record_vision_extraction("opponent_minions", enemy_minions)

            # RQ3: Update turn efficiency start state
            if hasattr(self, 'research_collector') and self.research_collector.current_turn_efficiency:
                # Calculate potential damage from attackable minions
                potential_damage = sum(m.get("attack", 0) for i, m in enumerate(friendly_minions)
                                       if i in attackable_indices)
                self.research_collector.update_turn_efficiency_start_state(
                    mana_available=current_mana,
                    playable_cards=len(playable_indices),
                    attackable_minions=len(attackable_indices),
                    potential_damage=potential_damage
                )

            # Update data collector with comprehensive board state
            self.data_collector.update_board_state(
                player_health=ph,
                opponent_health=oh,
                current_mana=current_mana,
                max_mana=max_mana,
                cards_in_hand=card_count,
                playable_cards=playable_indices,
                friendly_minions=friendly_minions,
                enemy_minions=enemy_minions,
                attackable_minions=attackable_indices
            )

            # Update turn start state in data collector
            self.data_collector.update_turn_start_state(
                mana=current_mana,
                hand_size=card_count,
                player_health=ph,
                opponent_health=oh,
                friendly_minions=len(friendly_minions),
                enemy_minions=len(enemy_minions)
            )

            # Cache card details in data collector
            card_details = self.memory.get_recent_history("card_details", k=1)
            if card_details:
                details_dict = card_details[0] if isinstance(card_details, list) else card_details
                if isinstance(details_dict, dict):
                    for idx, card_info in details_dict.items():
                        if isinstance(card_info, dict):
                            self.data_collector.update_card_details(
                                card_index=int(idx),
                                name=card_info.get("card_name", ""),
                                card_type=card_info.get("card_type", ""),
                                mana_cost=int(card_info.get("mana_cost", 0) or 0),
                                attack=int(card_info.get("attack", 0) or 0),
                                health=int(card_info.get("health", 0) or 0),
                                card_text=card_info.get("card_text", ""),
                                is_playable=int(idx) in playable_indices
                            )

        except Exception as e:
            logger.debug(f"Error updating turn metrics: {e}")

    def _parse_minion_string(self, minion_str: str) -> list:
        """Parse minion string to extract attack/health values."""
        minions = []
        if not minion_str or "none" in minion_str.lower():
            return minions

        import re
        # Look for patterns like "3/2" or "attack: 3, health: 2"
        stat_patterns = re.findall(r'(\d+)/(\d+)', minion_str)
        for i, (attack, health) in enumerate(stat_patterns):
            minions.append({
                "index": i,
                "attack": int(attack),
                "health": int(health)
            })

        return minions

    def _update_turn_strategy(self):
        """Update turn metrics with strategic mode."""
        try:
            strategic_plan = self.memory.get_recent_history("strategic_plan", k=1)
            if strategic_plan:
                plan = strategic_plan[0] if isinstance(strategic_plan, list) else strategic_plan
                mode = plan.get("strategic_mode", "BALANCED") if isinstance(plan, dict) else "BALANCED"
                reasoning = plan.get("reasoning", "") if isinstance(plan, dict) else ""
                self.metrics.update_turn_strategy(mode)
                self.data_collector.set_strategic_mode(mode, reasoning)
        except:
            pass

    def _set_neutral_strategy(self):
        """
        Set neutral/default strategic context for ablation experiments.
        This provides minimal strategic guidance without the strategic module.
        """
        neutral_strategy = {
            "strategic_mode": "NEUTRAL",
            "priority": "none",
            "win_condition": "none",
            "reasoning": "Strategic planning disabled for ablation study",
            "primary_goal": "Take appropriate actions",
            "play_priority": "none",
            "attack_priority": "none",
            "should_trade": "situational",
            "tactical_advice": "",
        }
        self.memory.update_info_history({
            "strategic_plan": neutral_strategy,
            "strategic_mode": "NEUTRAL",
            "turn_strategy": neutral_strategy
        })

    def _get_last_action(self) -> str:
        """Get the last executed action."""
        try:
            actions = self.memory.get_recent_history("actions", k=1)
            if actions:
                return actions[0] if isinstance(actions, list) else str(actions)
        except:
            pass
        return "unknown"

    def _classify_action(self, action: str) -> str:
        """Classify an action into a type."""
        action_lower = action.lower()
        if "end_turn" in action_lower:
            return "end_turn"
        elif "play_card" in action_lower:
            return "play_card"
        elif "attack_opponent" in action_lower:
            return "attack_face"
        elif "attack_enemy_minion" in action_lower:
            return "attack_trade"
        elif "hover_over_card" in action_lower:
            return "hover_card"
        elif "use_hero_power" in action_lower:
            return "hero_power"
        elif "view_game_state" in action_lower:
            return "view_state"
        return "other"

    def _update_metrics_for_action(self, action_type: str):
        """Update metrics based on action type."""
        action_string = self._get_last_action()

        if action_type == "play_card":
            self.metrics.add_card_played()
            # Get actual mana cost from card details
            mana_cost = self._get_card_mana_cost_from_action(action_string)
            if mana_cost <= 0:
                # Try to get from card details cache
                mana_cost = self._lookup_card_mana_cost(action_string)
            self.metrics.add_mana_spent(mana_cost if mana_cost > 0 else 0)

            # Record detailed card play
            self._record_card_play_details(action_string)

            # RQ3: Update turn efficiency with actual mana cost
            if hasattr(self, 'research_collector') and self.research_collector.current_turn_efficiency:
                self.research_collector.update_turn_efficiency_action(
                    action_type=action_type,
                    action_string=action_string,
                    mana_spent=mana_cost,
                    card_played=True
                )

        elif action_type in ["attack_face", "attack_trade"]:
            self.metrics.add_attack()

            # Record attack with actual damage value
            damage = self._record_attack_details(action_string, action_type)
            is_face = action_type == "attack_face"

            # RQ3: Update turn efficiency with actual damage
            if hasattr(self, 'research_collector') and self.research_collector.current_turn_efficiency:
                self.research_collector.update_turn_efficiency_action(
                    action_type=action_type,
                    action_string=action_string,
                    attack_made=True,
                    damage_dealt=damage,
                    is_face_damage=is_face
                )

        elif action_type == "hero_power":
            # Hero power costs 2 mana
            self.metrics.add_mana_spent(2)
            if hasattr(self, 'research_collector') and self.research_collector.current_turn_efficiency:
                self.research_collector.update_turn_efficiency_action(
                    action_type=action_type,
                    action_string=action_string,
                    mana_spent=2
                )

        elif action_type == "end_turn":
            # Track end_turn action
            if hasattr(self, 'research_collector') and self.research_collector.current_turn_efficiency:
                self.research_collector.update_turn_efficiency_action(
                    action_type=action_type,
                    action_string=action_string
                )

    def _lookup_card_mana_cost(self, action_string: str) -> int:
        """Look up card mana cost from cached card details."""
        try:
            import re
            # Parse card_index from action string
            match = re.search(r'card_index\s*=\s*(\d+)', action_string)
            if not match:
                return 0

            card_index = int(match.group(1))

            # Try to get from memory (card details stored during information gathering)
            card_details = self.memory.get_recent_history("card_details", k=1)
            if card_details:
                details = card_details[0] if isinstance(card_details, list) else card_details
                if isinstance(details, dict):
                    card_info = details.get(str(card_index)) or details.get(card_index)
                    if card_info and isinstance(card_info, dict):
                        mana_cost = card_info.get("mana_cost", 0)
                        if mana_cost:
                            return int(mana_cost)
        except Exception as e:
            logger.debug(f"Error looking up card mana cost: {e}")
        return 0

    def _get_card_mana_cost_from_action(self, action_string: str) -> int:
        """Extract card index from action and look up mana cost."""
        try:
            import re
            # Parse card_index from play_card(card_index=X, ...)
            match = re.search(r'card_index\s*=\s*(\d+)', action_string)
            if match:
                card_index = int(match.group(1))
                card_info = self.data_collector.get_card_details(card_index)
                if card_info:
                    return card_info.mana_cost
        except:
            pass
        return 1  # Default fallback

    def _record_card_play_details(self, action_string: str):
        """Record detailed card play information."""
        try:
            import re
            # Parse card_index
            match = re.search(r'card_index\s*=\s*(\d+)', action_string)
            if not match:
                return

            card_index = int(match.group(1))
            card_info = self.data_collector.get_card_details(card_index)

            # Parse target_type if present
            target_match = re.search(r'target_type\s*=\s*[\'"]?(\w+)[\'"]?', action_string)
            target_type = target_match.group(1) if target_match else "board"

            # Start action and record
            self.data_collector.start_action("play_card", action_string)

            if card_info:
                self.data_collector.record_card_play(
                    card_index=card_index,
                    mana_cost=card_info.mana_cost,
                    card_name=card_info.name,
                    card_type=card_info.card_type,
                    attack=card_info.attack,
                    health=card_info.health,
                    target_type=target_type
                )
            else:
                # No cached card info, record with minimal data
                self.data_collector.record_card_play(
                    card_index=card_index,
                    mana_cost=1,  # Unknown
                    target_type=target_type
                )

            self.data_collector.end_action(success=True)

        except Exception as e:
            logger.debug(f"Error recording card play details: {e}")

    def _record_attack_details(self, action_string: str, action_type: str) -> int:
        """Record detailed attack information with damage values. Returns damage dealt."""
        damage_dealt = 0
        try:
            import re

            # For attack_opponent (face damage)
            if action_type == "attack_face":
                match = re.search(r'minion_index\s*=\s*(\d+)', action_string)
                if match:
                    minion_index = int(match.group(1))
                    # Get minion's attack value
                    attack_value = self.data_collector.get_minion_attack(minion_index, is_friendly=True)
                    damage_dealt = attack_value

                    self.data_collector.start_action("attack_face", action_string)
                    self.data_collector.record_attack(
                        attacker_index=minion_index,
                        attacker_attack=attack_value,
                        target_type="face",
                        damage_dealt=attack_value
                    )
                    self.data_collector.end_action(success=True)

            # For attack_enemy_minion (trading)
            elif action_type == "attack_trade":
                attacker_match = re.search(r'attacker_index\s*=\s*(\d+)', action_string)
                target_match = re.search(r'target_index\s*=\s*(\d+)', action_string)

                if attacker_match:
                    attacker_index = int(attacker_match.group(1))
                    target_index = int(target_match.group(1)) if target_match else 0

                    # Get minion's attack value
                    attack_value = self.data_collector.get_minion_attack(attacker_index, is_friendly=True)
                    damage_dealt = attack_value

                    self.data_collector.start_action("attack_trade", action_string)
                    self.data_collector.record_attack(
                        attacker_index=attacker_index,
                        attacker_attack=attack_value,
                        target_type="minion",
                        target_index=target_index,
                        damage_dealt=attack_value
                    )
                    self.data_collector.end_action(success=True)

        except Exception as e:
            logger.debug(f"Error recording attack details: {e}")

        return damage_dealt

    def _finalize_turn_metrics(self):
        """Finalize turn metrics when turn ends (called when end_turn action is executed)."""
        try:
            # Update end-of-turn health
            player_health = self.memory.get_recent_history("player_health", k=1)
            opponent_health = self.memory.get_recent_history("opponent_health", k=1)
            if player_health and opponent_health:
                try:
                    ph = int(player_health[0]) if isinstance(player_health, list) else int(player_health)
                    oh = int(opponent_health[0]) if isinstance(opponent_health, list) else int(opponent_health)
                    self.metrics.update_turn_health(ph, oh, is_start=False)

                    # Calculate damage dealt this turn
                    if self.metrics.current_turn:
                        damage = self.metrics.current_turn.opponent_health_start - oh
                        if damage > 0:
                            self.metrics.current_turn.damage_dealt = damage

                    # Update data collector end state
                    friendly_minions = len(self.data_collector.friendly_minions)
                    enemy_minions = len(self.data_collector.enemy_minions)
                    card_count = 0
                    mana_remaining = 0
                    try:
                        info = self.memory.get_recent_history("vision_summary", k=1)
                        if info:
                            info_data = info[0] if isinstance(info, list) else info
                            if isinstance(info_data, dict):
                                cards_str = info_data.get("cards_in_hand", "")
                                if "Number of cards:" in cards_str:
                                    card_count = int(cards_str.split("Number of cards:")[1].split()[0])
                                mana_str = info_data.get("current_mana", "0/0")
                                mana_remaining = int(mana_str.split('/')[0])
                    except:
                        pass

                    self.data_collector.update_turn_end_state(
                        mana=mana_remaining,
                        hand_size=card_count,
                        player_health=ph,
                        opponent_health=oh,
                        friendly_minions=friendly_minions,
                        enemy_minions=enemy_minions
                    )

                    # RQ3: Update research collector with end-of-turn mana for efficiency calculation
                    if hasattr(self, 'research_collector') and self.research_collector.current_turn_efficiency:
                        self.research_collector.update_turn_efficiency_end_state(mana_remaining)

                except:
                    pass
        except:
            pass

        self.metrics.end_turn()
        self.data_collector.end_turn()

        # RQ3: End turn efficiency tracking and calculate final metrics
        if hasattr(self, 'research_collector') and self.research_collector.current_turn_efficiency:
            self.research_collector.end_turn_efficiency()

    def _check_health_for_outcome(self) -> str:
        """Check if game ended based on health values."""
        try:
            player_health = self.memory.get_recent_history("player_health", k=1)
            opponent_health = self.memory.get_recent_history("opponent_health", k=1)
            if player_health and opponent_health:
                ph = int(player_health[0]) if isinstance(player_health, list) else int(player_health)
                oh = int(opponent_health[0]) if isinstance(opponent_health, list) else int(opponent_health)
                return self.metrics.detect_game_outcome(ph, oh)
        except:
            pass
        return None

    def _detect_game_outcome(self) -> str:
        """Detect game outcome from current game state."""
        # Try health-based detection first
        outcome = self._check_health_for_outcome()
        if outcome:
            return outcome
        return "unknown"


    def run_information_gathering(self):

        # 1. Prepare the parameters to call llm api
        self.information_gathering_preprocess()

        # 2. Call llm api to information gathering
        response = self.information_gathering()

        # 3. Postprocess the response
        self.information_gathering_postprocess(response)


    def run_strategic_planning(self):
        """
        Analyzes game state and determines overall strategic approach.
        This guides tactical decisions in action planning.
        """
        logger.info("Running strategic planning module...")

        # Call strategic planning provider
        strategic_plan = self.strategic_planning()

        # Strategic plan is already stored in memory by the provider
        logger.info(f"Strategic mode determined: {strategic_plan.get('strategic_mode', 'BALANCED')}")


    def run_self_reflection(self):
        # 1. Prepare the parameters to call llm api
        self.self_reflection_preprocess()

        # 2. Call llm api for self reflection
        response = self.self_reflection()

        # 3. Postprocess the response
        self.self_reflection_postprocess(response)


    def run_task_inference(self):

        # 1. Prepare the parameters to call llm api
        self.task_inference_preprocess()

        # 2. Call llm api for task inference
        response = self.task_inference()

        # 3. Postprocess the response
        self.task_inference_postprocess(response)


    def run_action_planning(self):

        # 1. Prepare the parameters to call llm api
        self.action_planning_preprocess()

        # 2. Call llm api for action planning
        response = self.action_planning()

        # 3. Postprocess the response
        self.action_planning_postprocess(response)

        # 4. Record decision point for RQ3 before execution
        self._record_decision_point()

        # 5. Execute the actions
        self.skill_execute()

        # 6. Augment the screen shot
        self.augment()

    def _record_decision_point(self):
        """Record a strategic decision point for RQ3 expert review."""
        if not hasattr(self, 'research_collector'):
            return

        try:
            # Get current game state
            game_state = {}

            # Get health values
            player_health = self.memory.get_recent_history("player_health", k=1)
            opponent_health = self.memory.get_recent_history("opponent_health", k=1)
            if player_health:
                game_state["player_health"] = int(player_health[0]) if isinstance(player_health, list) else int(player_health)
            if opponent_health:
                game_state["opponent_health"] = int(opponent_health[0]) if isinstance(opponent_health, list) else int(opponent_health)

            # Get mana
            info = self.memory.get_recent_history("vision_summary", k=1)
            if info:
                info_data = info[0] if isinstance(info, list) else info
                if isinstance(info_data, dict):
                    mana_str = info_data.get("current_mana", "0/0")
                    try:
                        parts = mana_str.split('/')
                        game_state["mana_available"] = int(parts[0])
                    except:
                        game_state["mana_available"] = 0

                    # Get playable/attackable info
                    playable = info_data.get("playable_cards", "")
                    attackable = info_data.get("attackable_minions", "")

                    import re
                    if playable and "none" not in str(playable).lower():
                        game_state["playable_cards"] = [int(x) for x in re.findall(r'\d+', str(playable))]
                    else:
                        game_state["playable_cards"] = []

                    if attackable and "none" not in str(attackable).lower():
                        game_state["attackable_minions"] = [int(x) for x in re.findall(r'\d+', str(attackable))]
                    else:
                        game_state["attackable_minions"] = []

            # Get action and reasoning from memory
            action_taken = self._get_last_action()
            action_type = self._classify_action(action_taken)

            reasoning = ""
            try:
                reasoning_history = self.memory.get_recent_history("action_reasoning", k=1)
                if reasoning_history:
                    reasoning = reasoning_history[0] if isinstance(reasoning_history, list) else str(reasoning_history)
            except:
                pass

            # Get strategic mode
            strategic_mode = "BALANCED"
            try:
                strategic_plan = self.memory.get_recent_history("strategic_plan", k=1)
                if strategic_plan:
                    plan = strategic_plan[0] if isinstance(strategic_plan, list) else strategic_plan
                    if isinstance(plan, dict):
                        strategic_mode = plan.get("strategic_mode", "BALANCED")
            except:
                pass

            # Get vision record ID for linking
            vision_record_id = ""
            if self.research_collector.vision_records:
                latest_vision = self.research_collector.vision_records[-1]
                idx = len(self.research_collector.vision_records) - 1
                vision_record_id = f"vision_{self.research_collector.session_id}_{idx:04d}"

            # Record the decision point
            turn_number = self.current_turn_number if hasattr(self, 'current_turn_number') else 0
            if self.research_collector.current_turn_efficiency:
                turn_number = self.research_collector.current_turn_efficiency.turn_number

            self.research_collector.record_decision_point(
                turn_number=turn_number,
                game_state=game_state,
                action_taken=action_taken,
                action_type=action_type,
                reasoning=reasoning,
                strategic_mode=strategic_mode,
                vision_record_id=vision_record_id,
                vision_verified=False  # Will be set during annotation
            )

        except Exception as e:
            logger.debug(f"Error recording decision point: {e}")


    def run_skill_curation(self):

        # 1. Call skill curation
        self.skill_curation()


def exit_cleanup(runner):
    logger.write("Exiting pipeline.")
    runner.pipeline_shutdown("exit_cleanup")


def entry(args):

    task_description = "No Task"

    task_id, subtask_id = 1, 0
    try:
        # Read end to end task description from config file
        task_description = kget(config.env_config, constants.TASK_DESCRIPTION_LIST, default='')[task_id-1][constants.TASK_DESCRIPTION]
        if subtask_id > 0:
            task_description = kget(config.env_config, constants.TASK_DESCRIPTION_LIST, default='')[task_id-1][constants.SUB_TASK_DESCRIPTION_LIST][subtask_id-1]
    except:
        logger.warn(f"Task description is not found for task_id: {task_id} and/or subtask_id: {subtask_id}")
        logger.warn(f"Using default input value: {task_description}")

    pipelineRunner = PipelineRunner(llm_provider_config_path=args.llmProviderConfig,
                                    embed_provider_config_path=args.embedProviderConfig,
                                    task_description=task_description,
                                    use_self_reflection = True,
                                    use_task_inference = True)

    atexit.register(exit_cleanup, pipelineRunner)

    pipelineRunner.run()