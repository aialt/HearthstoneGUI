#!/usr/bin/env python3
"""Experiment runner for Hearthstone agent experiments."""

import argparse
import importlib
import os
import sys
import json
import time
from datetime import datetime
from typing import List, Dict, Any, Optional

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent.config import Config
from agent.gameio import GameManager  # Must import before config.load_env_config()
from agent.config.experiment_config import (
    ExperimentConfig, ExperimentType, LLMType,
    get_experiment_config, list_experiments, EXPERIMENT_PRESETS
)
from agent.log import Logger

config = Config()
logger = Logger()


def get_llm_config_path(llm_type: LLMType) -> str:
    """Get the LLM config file path for a given LLM type."""
    config_map = {
        LLMType.GPT4O: "./conf/openai_config.json",
        LLMType.GPT5: "./conf/gpt5_config.json",
        LLMType.CLAUDE_OPUS: "./conf/claude_opus_config.json",
        LLMType.CLAUDE_SONNET: "./conf/claude_sonnet_config.json",
    }
    return config_map.get(llm_type, "./conf/openai_config.json")


def get_embed_config_path(llm_type: LLMType) -> str:
    """Get the embedding config file path."""
    # All experiments use OpenAI for embeddings
    return "./conf/openai_config.json"


def get_vision_llm_config_path(exp_config: ExperimentConfig) -> str:
    """
    Get the LLM config path for vision tasks.
    Uses GPT-4o by default to keep costs down while testing other LLMs.
    """
    if exp_config.use_separate_vision_llm:
        return get_llm_config_path(exp_config.vision_llm_type)
    else:
        return get_llm_config_path(exp_config.llm_type)


def get_decision_llm_config_path(exp_config: ExperimentConfig) -> str:
    """
    Get the LLM config path for decision-making tasks.
    This is the LLM being tested in the experiment.
    """
    return get_llm_config_path(exp_config.llm_type)


def run_random_agent_experiment(exp_config: ExperimentConfig, num_games: int = 1):
    """Run the Random Agent baseline experiment."""
    from agent.gameio import GameManager
    from agent.provider.llm.llm_factory import LLMFactory
    from agent.environment.skill_registry_factory import SkillRegistryFactory
    from agent.environment.ui_control_factory import UIControlFactory
    from agent.memory import LocalMemory
    from agent.gameio.io_env import IOEnvironment
    from agent.provider.module.random_agent import RandomAgentProvider
    from agent.provider.module.turn_detector import TurnDetector
    from agent.provider.module.experiment_metrics import ExperimentMetricsTracker
    from agent.provider import SkillExecuteProvider
    from agent.provider.module.information_gathering import HearthstoneInformationGatheringProvider
    from agent.provider.module.game_data_collector import GameDataCollector

    logger.write(f"\n{'='*70}")
    logger.write(f"RUNNING EXPERIMENT: {exp_config.experiment_name}")
    logger.write(f"Type: Random Agent Baseline")
    logger.write(f"{'='*70}\n")

    # Initialize components
    io_env = IOEnvironment()
    memory = LocalMemory()
    metrics = ExperimentMetricsTracker()
    data_collector = GameDataCollector()

    # Initialize LLM for vision (needed for parsing game state)
    lf = LLMFactory()
    llm_provider, embed_provider = lf.create(
        get_llm_config_path(LLMType.GPT4O),
        get_embed_config_path(LLMType.GPT4O)
    )

    # Initialize skill registry and UI control
    srf = SkillRegistryFactory()
    srf.register_builder(config.env_short_name, config.skill_registry_name)
    skill_registry = srf.create(config.env_short_name,
                                skill_configs=config.skill_configs,
                                embedding_provider=embed_provider)

    ucf = UIControlFactory()
    ucf.register_builder(config.env_short_name, config.ui_control_name)
    ui_control = ucf.create(config.env_short_name)

    # Initialize game manager
    gm = GameManager(env_name=config.env_name,
                     embedding_provider=embed_provider,
                     llm_provider=llm_provider,
                     skill_registry=skill_registry,
                     ui_control=ui_control)

    # Initialize random agent
    random_agent = RandomAgentProvider(seed=exp_config.random_seed)

    # Initialize turn detector
    turn_detector = TurnDetector(ui_control)

    # Initialize skill executor
    skill_execute = SkillExecuteProvider(gm=gm)

    # Minimal information gathering for parsing valid actions
    info_provider = HearthstoneInformationGatheringProvider(
        llm_provider=llm_provider,
        gm=gm,
        **config.provider_configs.information_gathering_provider
    )

    for game_num in range(num_games):
        logger.write(f"\n--- Game {game_num + 1}/{num_games} ---\n")

        # Start metrics tracking
        metrics.start_game(
            experiment_name=exp_config.experiment_name,
            experiment_type=exp_config.experiment_type.value,
            llm_model="random"
        )

        # Start data collection
        data_collector.start_game(
            experiment_name=exp_config.experiment_name,
            experiment_type=exp_config.experiment_type.value,
            llm_model="random"
        )

        # Switch to game
        gm.switch_to_game()

        turn = 0
        game_outcome = "unknown"
        max_turns = 50

        while turn < max_turns:
            try:
                # Wait for player turn
                turn_state = turn_detector.wait_for_player_turn()

                if turn_state == 'timeout':
                    game_outcome = "timeout"
                    break

                if turn_state == 'player_ready_to_end':
                    gm.execute_actions(["end_turn()"])
                    continue

                turn += 1
                logger.write(f"Turn {turn}")

                # Start turn tracking
                data_collector.start_turn(turn)

                # Capture screenshot
                screenshot = gm.capture_screen()
                memory.update_info_history({"images": screenshot})

                # Get basic game info (minimal vision processing)
                try:
                    info_response = info_provider()

                    # Update data collector with board state
                    _update_data_collector_from_memory(data_collector, memory, turn)
                except Exception as e:
                    logger.error(f"Info gathering error: {e}")

                # Get random action
                metrics.start_decision("random_agent")
                result = random_agent()
                action = result.get("action", "end_turn()")
                metrics.end_decision()

                # Record action
                action_type = random_agent._classify_action(action)
                metrics.record_action(action_type)

                # Record action in data collector
                _record_action_in_collector(data_collector, action, action_type)

                logger.write(f"Action: {action}")

                # Execute action (agent already stored skill_steps in memory)
                try:
                    skill_execute()
                except Exception as e:
                    logger.error(f"Execution error: {e}")
                    metrics.record_error("action_execution", str(e))

                # Check for game end
                player_health = memory.get_recent_history("player_health", k=1)
                opponent_health = memory.get_recent_history("opponent_health", k=1)

                if player_health and opponent_health:
                    try:
                        ph = int(player_health[0]) if isinstance(player_health, list) else int(player_health)
                        oh = int(opponent_health[0]) if isinstance(opponent_health, list) else int(opponent_health)

                        if ph <= 0:
                            game_outcome = "loss"
                            break
                        elif oh <= 0:
                            game_outcome = "win"
                            break
                    except:
                        pass

            except KeyboardInterrupt:
                game_outcome = "interrupted"
                break
            except Exception as e:
                logger.error(f"Error in game loop: {e}")
                metrics.record_error("other", str(e))

        # End game metrics
        ph = 0
        oh = 0
        try:
            player_health = memory.get_recent_history("player_health", k=1)
            opponent_health = memory.get_recent_history("opponent_health", k=1)
            if player_health:
                ph = int(player_health[0]) if isinstance(player_health, list) else int(player_health)
            if opponent_health:
                oh = int(opponent_health[0]) if isinstance(opponent_health, list) else int(opponent_health)
        except:
            pass

        metrics.end_game(game_outcome, ph, oh, turn)
        data_collector.end_game(game_outcome)
        logger.write(f"Game ended: {game_outcome}")

    # Cleanup
    gm.cleanup_io()

    return metrics.get_experiment_comparison()


def _update_data_collector_from_memory(data_collector, memory, turn: int):
    """Update data collector with game state from memory."""
    try:
        import re

        # Get vision summary
        info_history = memory.get_recent_history("vision_summary", k=1)
        if not info_history:
            return

        info = info_history[0] if isinstance(info_history, list) else info_history
        if not isinstance(info, dict):
            return

        # Parse mana
        mana_str = info.get("current_mana", "0/0")
        current_mana = 0
        max_mana = 0
        try:
            parts = mana_str.split('/')
            current_mana = int(parts[0])
            max_mana = int(parts[1]) if len(parts) > 1 else current_mana
        except:
            pass

        # Parse cards
        cards_str = info.get("cards_in_hand", "")
        card_count = 0
        try:
            if "Number of cards:" in cards_str:
                card_count = int(cards_str.split("Number of cards:")[1].split()[0])
        except:
            pass

        # Parse playable cards
        playable_str = info.get("playable_cards", "")
        playable_indices = []
        try:
            if playable_str and "none" not in playable_str.lower():
                playable_indices = [int(x) for x in re.findall(r'\d+', playable_str)]
        except:
            pass

        # Get health values
        player_health = memory.get_recent_history("player_health", k=1)
        opponent_health = memory.get_recent_history("opponent_health", k=1)
        ph = 30
        oh = 30
        try:
            if player_health:
                ph = int(player_health[0]) if isinstance(player_health, list) else int(player_health)
            if opponent_health:
                oh = int(opponent_health[0]) if isinstance(opponent_health, list) else int(opponent_health)
        except:
            pass

        # Parse attackable minions
        attackable = info.get("attackable_minions", "")
        attackable_indices = []
        try:
            if attackable and "none" not in attackable.lower():
                attackable_indices = [int(x) for x in re.findall(r'\d+', attackable)]
        except:
            pass

        # Parse minion info
        friendly_minions = []
        enemy_minions = []
        try:
            board_state = memory.get_recent_history("board_state", k=1)
            if board_state:
                bs = board_state[0] if isinstance(board_state, list) else board_state
                if isinstance(bs, dict):
                    friendly_str = bs.get("player_minions", "")
                    enemy_str = bs.get("opponent_minions", "")

                    # Parse minions
                    for i, (attack, health) in enumerate(re.findall(r'(\d+)/(\d+)', friendly_str)):
                        friendly_minions.append({"index": i, "attack": int(attack), "health": int(health)})
                    for i, (attack, health) in enumerate(re.findall(r'(\d+)/(\d+)', enemy_str)):
                        enemy_minions.append({"index": i, "attack": int(attack), "health": int(health)})
        except:
            pass

        # Update data collector
        data_collector.update_board_state(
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

        data_collector.update_turn_start_state(
            mana=current_mana,
            hand_size=card_count,
            player_health=ph,
            opponent_health=oh,
            friendly_minions=len(friendly_minions),
            enemy_minions=len(enemy_minions)
        )

        # Cache card details
        card_details = memory.get_recent_history("card_details", k=1)
        if card_details:
            details_dict = card_details[0] if isinstance(card_details, list) else card_details
            if isinstance(details_dict, dict):
                for idx, card_info in details_dict.items():
                    if isinstance(card_info, dict):
                        data_collector.update_card_details(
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
        logger.debug(f"Error updating data collector from memory: {e}")


def _record_action_in_collector(data_collector, action: str, action_type: str):
    """Record an action in the data collector with details."""
    try:
        import re

        if action_type == "play_card":
            # Parse card_index
            match = re.search(r'card_index\s*=\s*(\d+)', action)
            if match:
                card_index = int(match.group(1))
                card_info = data_collector.get_card_details(card_index)

                target_match = re.search(r'target_type\s*=\s*[\'"]?(\w+)[\'"]?', action)
                target_type = target_match.group(1) if target_match else "board"

                data_collector.start_action("play_card", action)
                if card_info:
                    data_collector.record_card_play(
                        card_index=card_index,
                        mana_cost=card_info.mana_cost,
                        card_name=card_info.name,
                        card_type=card_info.card_type,
                        attack=card_info.attack,
                        health=card_info.health,
                        target_type=target_type
                    )
                else:
                    data_collector.record_card_play(card_index=card_index, mana_cost=1, target_type=target_type)
                data_collector.end_action(success=True)

        elif action_type == "attack_face":
            match = re.search(r'minion_index\s*=\s*(\d+)', action)
            if match:
                minion_index = int(match.group(1))
                attack_value = data_collector.get_minion_attack(minion_index, is_friendly=True)

                data_collector.start_action("attack_face", action)
                data_collector.record_attack(
                    attacker_index=minion_index,
                    attacker_attack=attack_value,
                    target_type="face",
                    damage_dealt=attack_value
                )
                data_collector.end_action(success=True)

        elif action_type == "attack_trade":
            attacker_match = re.search(r'attacker_index\s*=\s*(\d+)', action)
            target_match = re.search(r'target_index\s*=\s*(\d+)', action)

            if attacker_match:
                attacker_index = int(attacker_match.group(1))
                target_index = int(target_match.group(1)) if target_match else 0
                attack_value = data_collector.get_minion_attack(attacker_index, is_friendly=True)

                data_collector.start_action("attack_trade", action)
                data_collector.record_attack(
                    attacker_index=attacker_index,
                    attacker_attack=attack_value,
                    target_type="minion",
                    target_index=target_index,
                    damage_dealt=attack_value
                )
                data_collector.end_action(success=True)

        elif action_type == "end_turn":
            data_collector.end_turn()

    except Exception as e:
        logger.debug(f"Error recording action in collector: {e}")


def run_direct_llm_experiment(exp_config: ExperimentConfig, num_games: int = 1):
    """Run the Direct LLM baseline experiment."""
    from agent.gameio import GameManager
    from agent.provider.llm.llm_factory import LLMFactory
    from agent.environment.skill_registry_factory import SkillRegistryFactory
    from agent.environment.ui_control_factory import UIControlFactory
    from agent.memory import LocalMemory
    from agent.gameio.io_env import IOEnvironment
    from agent.provider.module.direct_llm_agent import DirectLLMAgentProvider, DirectLLMAgentWithHoverProvider
    from agent.provider.module.turn_detector import TurnDetector
    from agent.provider.module.experiment_metrics import ExperimentMetricsTracker
    from agent.provider import SkillExecuteProvider
    from agent.provider.module.game_data_collector import GameDataCollector

    # Check if this experiment uses card hovering (two-phase)
    use_card_hover = getattr(exp_config, 'use_card_hover', False)

    logger.write(f"\n{'='*70}")
    logger.write(f"RUNNING EXPERIMENT: {exp_config.experiment_name}")
    logger.write(f"Type: Direct LLM Baseline {'(Two-Phase with Hover)' if use_card_hover else '(Single-Phase)'}")
    logger.write(f"LLM: {exp_config.llm_model_id}")
    logger.write(f"Card Hover: {use_card_hover}")
    logger.write(f"{'='*70}\n")

    # Initialize components
    io_env = IOEnvironment()
    memory = LocalMemory()
    metrics = ExperimentMetricsTracker()
    data_collector = GameDataCollector()

    # Initialize LLM
    lf = LLMFactory()
    llm_provider, embed_provider = lf.create(
        get_llm_config_path(exp_config.llm_type),
        get_embed_config_path(exp_config.llm_type)
    )

    # Initialize skill registry and UI control
    srf = SkillRegistryFactory()
    srf.register_builder(config.env_short_name, config.skill_registry_name)
    skill_registry = srf.create(config.env_short_name,
                                skill_configs=config.skill_configs,
                                embedding_provider=embed_provider)

    ucf = UIControlFactory()
    ucf.register_builder(config.env_short_name, config.ui_control_name)
    ui_control = ucf.create(config.env_short_name)

    # Initialize game manager
    gm = GameManager(env_name=config.env_name,
                     embedding_provider=embed_provider,
                     llm_provider=llm_provider,
                     skill_registry=skill_registry,
                     ui_control=ui_control)

    # Initialize direct LLM agent - use two-phase if hover is enabled
    if use_card_hover:
        # Initialize vision analyzer for card detail extraction
        from agent.provider.vision.hearthstone_vision_analyzer import HearthstoneVisionAnalyzer
        vision_analyzer = HearthstoneVisionAnalyzer(llm_provider=llm_provider)

        direct_agent = DirectLLMAgentWithHoverProvider(
            llm_provider=llm_provider,
            gm=gm,
            vision_analyzer=vision_analyzer
        )
        logger.write("Using Two-Phase Direct LLM Agent with Card Hover")
    else:
        direct_agent = DirectLLMAgentProvider(llm_provider=llm_provider, gm=gm)
        logger.write("Using Single-Phase Direct LLM Agent")

    # Initialize turn detector
    turn_detector = TurnDetector(ui_control)

    # Initialize skill executor
    skill_execute = SkillExecuteProvider(gm=gm)

    for game_num in range(num_games):
        logger.write(f"\n--- Game {game_num + 1}/{num_games} ---\n")

        # Start metrics tracking
        metrics.start_game(
            experiment_name=exp_config.experiment_name,
            experiment_type=exp_config.experiment_type.value,
            llm_model=exp_config.llm_model_id
        )

        # Start data collection
        data_collector.start_game(
            experiment_name=exp_config.experiment_name,
            experiment_type=exp_config.experiment_type.value,
            llm_model=exp_config.llm_model_id
        )

        # Switch to game
        gm.switch_to_game()

        turn = 0
        game_outcome = "unknown"
        max_turns = 50

        while turn < max_turns:
            try:
                # Wait for player turn
                turn_state = turn_detector.wait_for_player_turn()

                if turn_state == 'timeout':
                    game_outcome = "timeout"
                    break

                if turn_state == 'player_ready_to_end':
                    gm.execute_actions(["end_turn()"])
                    continue

                turn += 1
                logger.write(f"Turn {turn}")

                # Start turn tracking
                data_collector.start_turn(turn)

                # Capture screenshot
                screenshot = gm.capture_screen()
                memory.update_info_history({"images": screenshot})

                # Get action from direct LLM
                metrics.start_decision("direct_llm")
                result = direct_agent()
                action = result.get("action", "end_turn()")
                metrics.end_decision()

                # Record LLM usage
                token_usage = result.get("token_usage", {})
                total_tokens = token_usage.get("prompt_tokens", 0) + token_usage.get("completion_tokens", 0)
                metrics.record_llm_call(
                    "direct_llm",
                    token_usage.get("prompt_tokens", 0),
                    token_usage.get("completion_tokens", 0)
                )
                data_collector.record_llm_usage(total_tokens, result.get("reasoning", ""))

                # Classify and record action
                action_lower = action.lower()
                if "play_card" in action_lower:
                    action_type = "play_card"
                elif "attack_opponent" in action_lower:
                    action_type = "attack_face"
                elif "attack_enemy" in action_lower:
                    action_type = "attack_trade"
                elif "end_turn" in action_lower:
                    action_type = "end_turn"
                else:
                    action_type = "other"
                metrics.record_action(action_type)

                # Record action in data collector
                _record_action_in_collector(data_collector, action, action_type)

                logger.write(f"Action: {action}")

                # Execute action (agent already stored skill_steps in memory)
                try:
                    skill_execute()
                except Exception as e:
                    logger.error(f"Execution error: {e}")
                    metrics.record_error("action_execution", str(e))
                    data_collector.record_error(str(e))

            except KeyboardInterrupt:
                game_outcome = "interrupted"
                break
            except Exception as e:
                logger.error(f"Error in game loop: {e}")
                metrics.record_error("other", str(e))
                data_collector.record_error(str(e))

        # End game
        metrics.end_game(game_outcome, 0, 0, turn)
        data_collector.end_game(game_outcome)
        logger.write(f"Game ended: {game_outcome}")

    # Cleanup
    gm.cleanup_io()

    return metrics.get_experiment_comparison()


def run_ablation_experiment(exp_config: ExperimentConfig, num_games: int = 1):
    """Run an ablation experiment (no self-reflection or no strategic module)."""
    from agent.runner.hearthstone_runner import PipelineRunner

    logger.write(f"\n{'='*70}")
    logger.write(f"RUNNING EXPERIMENT: {exp_config.experiment_name}")
    logger.write(f"Type: {exp_config.experiment_type.value}")
    logger.write(f"Self-Reflection: {exp_config.use_self_reflection}")
    logger.write(f"Strategic Planning: {exp_config.use_strategic_planning}")
    logger.write(f"Region-Based Extraction: {exp_config.use_region_based_extraction}")
    logger.write(f"Card Hover: {exp_config.use_card_hover}")
    logger.write(f"Decision LLM: {exp_config.llm_model_id} (board analysis, action planning)")
    logger.write(f"Card LLM: {exp_config.vision_llm_model_id} (individual card analysis only)")
    logger.write(f"{'='*70}\n")

    # Store experiment config in global config for access by modules
    config.experiment_config = exp_config

    # Run standard pipeline with ablation settings
    for game_num in range(num_games):
        logger.write(f"\n--- Game {game_num + 1}/{num_games} ---\n")

        # Get task description
        task_description = "Play cards and attack with minions."
        try:
            from agent.utils.dict_utils import kget
            from agent import constants
            task_description = kget(config.env_config, constants.TASK_DESCRIPTION_LIST, default='')[0][constants.TASK_DESCRIPTION]
        except:
            pass

        # Create pipeline runner with ablation settings
        # Card analysis uses GPT-4o, everything else uses test LLM
        # IMPORTANT: Pass experiment_config to constructor so ablation flags are read during init
        runner = PipelineRunner(
            llm_provider_config_path=get_decision_llm_config_path(exp_config),
            embed_provider_config_path=get_embed_config_path(exp_config.llm_type),
            task_description=task_description,
            use_self_reflection=exp_config.use_self_reflection,
            use_task_inference=exp_config.use_task_inference,
            use_strategic_planning=exp_config.use_strategic_planning,
            use_strategic_prompts=exp_config.use_strategic_prompts,
            experiment_config=exp_config,
            vision_llm_provider_config_path=get_vision_llm_config_path(exp_config),
        )

        # Run the pipeline
        runner.run()


def run_full_agent_experiment(exp_config: ExperimentConfig, num_games: int = 1):
    """Run the full agent with specified LLM."""
    from agent.runner.hearthstone_runner import PipelineRunner

    logger.write(f"\n{'='*70}")
    logger.write(f"RUNNING EXPERIMENT: {exp_config.experiment_name}")
    logger.write(f"Type: Full Agent")
    logger.write(f"Decision LLM: {exp_config.llm_model_id} (board analysis, action planning)")
    logger.write(f"Card LLM: {exp_config.vision_llm_model_id} (individual card analysis only)")
    logger.write(f"{'='*70}\n")

    for game_num in range(num_games):
        logger.write(f"\n--- Game {game_num + 1}/{num_games} ---\n")

        # Get task description
        task_description = "Play cards and attack with minions."
        try:
            from agent.utils.dict_utils import kget
            from agent import constants
            task_description = kget(config.env_config, constants.TASK_DESCRIPTION_LIST, default='')[0][constants.TASK_DESCRIPTION]
        except:
            pass

        # Create pipeline runner
        # Card analysis uses GPT-4o, everything else uses test LLM
        runner = PipelineRunner(
            llm_provider_config_path=get_decision_llm_config_path(exp_config),
            embed_provider_config_path=get_embed_config_path(exp_config.llm_type),
            task_description=task_description,
            use_self_reflection=True,
            use_task_inference=True,
            vision_llm_provider_config_path=get_vision_llm_config_path(exp_config),
        )

        runner.run()


def run_experiment(experiment_name: str, num_games: int = 1) -> Dict[str, Any]:
    """Run a specific experiment by name."""
    exp_config = get_experiment_config(experiment_name)

    if exp_config.experiment_type == ExperimentType.RANDOM_AGENT:
        return run_random_agent_experiment(exp_config, num_games)

    elif exp_config.experiment_type == ExperimentType.DIRECT_LLM:
        return run_direct_llm_experiment(exp_config, num_games)

    elif exp_config.experiment_type in [ExperimentType.NO_SELF_REFLECTION,
                                        ExperimentType.NO_STRATEGIC_MODULE,
                                        ExperimentType.NO_REFLECTION_NO_STRATEGY,
                                        ExperimentType.NO_REGIONS_NO_HOVER]:
        return run_ablation_experiment(exp_config, num_games)

    elif exp_config.experiment_type == ExperimentType.FULL_AGENT:
        return run_full_agent_experiment(exp_config, num_games)

    else:
        raise ValueError(f"Unknown experiment type: {exp_config.experiment_type}")


def run_all_experiments(num_games: int = 1) -> Dict[str, Dict[str, Any]]:
    """Run all available experiments."""
    results = {}

    for exp_name in list_experiments():
        logger.write(f"\n\n{'#'*70}")
        logger.write(f"# Starting experiment: {exp_name}")
        logger.write(f"{'#'*70}\n")

        try:
            result = run_experiment(exp_name, num_games)
            results[exp_name] = result
        except Exception as e:
            logger.error(f"Experiment {exp_name} failed: {e}")
            results[exp_name] = {"error": str(e)}

        # Short pause between experiments
        time.sleep(2)

    # Save combined results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = os.path.join(config.work_dir, f"all_experiments_{timestamp}.json")
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    logger.write(f"\nAll experiments completed. Results saved to: {results_path}")
    return results


def print_experiments_table():
    """Print a table of available experiments."""
    print("\n" + "="*80)
    print("AVAILABLE EXPERIMENTS")
    print("="*80)
    print(f"{'Name':<30} {'Type':<25} {'LLM':<20}")
    print("-"*80)

    for name, exp in EXPERIMENT_PRESETS.items():
        print(f"{name:<30} {exp.experiment_type.value:<25} {exp.llm_type.value:<20}")

    print("="*80 + "\n")

    print("Baselines:")
    print("  - random_agent: Random action selection (lower bound)")
    print("  - direct_gpt4o: Single prompt to GPT-4o without modular architecture")
    print()
    print("Ablations:")
    print("  - no_self_reflection: Disables self-reflection module")
    print("  - no_strategic_module: Removes strategic prompts")
    print()
    print("LLM Comparisons:")
    print("  - full_agent_gpt4o: Full agent with GPT-4o")
    print("  - full_agent_gpt5: Full agent with GPT-5/o3")
    print("  - full_agent_claude_opus: Full agent with Claude Opus")
    print("  - full_agent_claude_sonnet: Full agent with Claude Sonnet")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Run Hearthstone Agent experiments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python experiment_runner.py --experiment random_agent
    python experiment_runner.py --experiment direct_gpt4o --num_games 5
    python experiment_runner.py --experiment no_self_reflection
    python experiment_runner.py --list
    python experiment_runner.py --run_all --num_games 3
        """
    )

    parser.add_argument(
        "--experiment", "-e",
        type=str,
        help="Name of the experiment to run"
    )

    parser.add_argument(
        "--num_games", "-n",
        type=int,
        default=1,
        help="Number of games to play (default: 1)"
    )

    parser.add_argument(
        "--list", "-l",
        action="store_true",
        help="List all available experiments"
    )

    parser.add_argument(
        "--run_all",
        action="store_true",
        help="Run all experiments"
    )

    parser.add_argument(
        "--envConfig",
        type=str,
        default="./conf/env_config_hearthstone.json",
        help="Path to environment config"
    )

    args = parser.parse_args()

    # Load environment config
    config.load_env_config(args.envConfig)
    config.set_fixed_seed()

    if args.list:
        print_experiments_table()
        return

    if args.run_all:
        run_all_experiments(args.num_games)
        return

    if args.experiment:
        if args.experiment not in EXPERIMENT_PRESETS:
            print(f"Unknown experiment: {args.experiment}")
            print(f"Available experiments: {list(EXPERIMENT_PRESETS.keys())}")
            return

        run_experiment(args.experiment, args.num_games)
        return

    # If no arguments, print help
    parser.print_help()


if __name__ == "__main__":
    main()
