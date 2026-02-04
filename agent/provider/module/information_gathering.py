import json
from typing import Any, Dict, List
from copy import deepcopy

from agent.provider import BaseModuleProvider, BaseProvider
from agent.log import Logger
from agent.config import Config
from agent.memory import LocalMemory
from agent.provider import VideoRecordProvider
from agent import constants
from agent.utils.json_utils import parse_semi_formatted_text
from agent.utils.image_utils import segment_toolbar, segment_new_icon, segement_inventory

config = Config()
logger = Logger()
memory = LocalMemory()


class InformationGatheringProvider(BaseModuleProvider):

    def __init__(self,
                 *args,
                 template_path: str,
                 llm_provider: Any = None,
                 gm: Any = None,
                 **kwargs):

        super(InformationGatheringProvider, self).__init__(template_path = template_path, **kwargs)

        self.template_path = template_path
        self.llm_provider = llm_provider
        self.gm = gm


    @BaseModuleProvider.debug
    @BaseModuleProvider.error
    @BaseModuleProvider.write
    def __call__(self,
                 *args,
                 **kwargs):

        params = deepcopy(memory.working_area)

        self._check_input_keys(params)

        message_prompts = self.llm_provider.assemble_prompt(template_str=self.template, params=params)
        logger.debug(f'{logger.UPSTREAM_MASK}{json.dumps(message_prompts, ensure_ascii=False)}\n')

        response = {}
        try:
            response, info = self.llm_provider.create_completion(message_prompts)
            logger.debug(f'{logger.DOWNSTREAM_MASK}{response}\n')

            # Convert the response to dict
            response = parse_semi_formatted_text(response)

        except Exception as e:
            logger.error(f"Response of image description is not in the correct format: {e}, retrying...")

        self._check_output_keys(response)

        del params

        return response
    
import json
from typing import Any, Dict, List
from copy import deepcopy

from agent.provider import BaseModuleProvider, BaseProvider
from agent.log import Logger
from agent.config import Config
from agent.memory import LocalMemory
from agent.provider import VideoRecordProvider
from agent import constants
from agent.utils.json_utils import parse_semi_formatted_text
from agent.utils.image_utils import segment_toolbar, segment_new_icon, segement_inventory

config = Config()
logger = Logger()
memory = LocalMemory()


class InformationGatheringProvider(BaseModuleProvider):

    def __init__(self,
                 *args,
                 template_path: str,
                 llm_provider: Any = None,
                 gm: Any = None,
                 **kwargs):

        super(InformationGatheringProvider, self).__init__(template_path = template_path, **kwargs)

        self.template_path = template_path
        self.llm_provider = llm_provider
        self.gm = gm


    @BaseModuleProvider.debug
    @BaseModuleProvider.error
    @BaseModuleProvider.write
    def __call__(self,
                 *args,
                 **kwargs):

        params = deepcopy(memory.working_area)

        self._check_input_keys(params)

        message_prompts = self.llm_provider.assemble_prompt(template_str=self.template, params=params)
        logger.debug(f'{logger.UPSTREAM_MASK}{json.dumps(message_prompts, ensure_ascii=False)}\n')

        response = {}
        try:
            response, info = self.llm_provider.create_completion(message_prompts)
            logger.debug(f'{logger.DOWNSTREAM_MASK}{response}\n')

            # Convert the response to dict
            response = parse_semi_formatted_text(response)

        except Exception as e:
            logger.error(f"Response of image description is not in the correct format: {e}, retrying...")

        self._check_output_keys(response)

        del params

        return response
    
class HearthstoneInformationGatheringProvider(BaseProvider):
    def __init__(self,
                 *args,
                 llm_provider: Any = None,
                 card_llm_provider: Any = None,
                 gm: Any = None,
                 use_region_based_extraction: bool = True,
                 use_card_hover: bool = True,
                 **kwargs):
        """
        Initialize the Hearthstone information gathering provider.

        Args:
            llm_provider: LLM for board/game state analysis (the test LLM)
            card_llm_provider: LLM for individual card analysis (GPT-4o for cost efficiency).
                              If None, uses llm_provider for everything.
            gm: Game manager instance
            use_region_based_extraction: If True, crop screenshot into regions for analysis.
                                        If False, analyze full screenshot (ablation mode).
            use_card_hover: If True, hover over cards to get detailed info.
                           If False, skip hovering (ablation mode).
        """
        super(HearthstoneInformationGatheringProvider, self).__init__()
        self.llm_provider = llm_provider
        self.card_llm_provider = card_llm_provider
        self.gm = gm
        self.memory = LocalMemory()

        # Ablation flags
        self.use_region_based_extraction = use_region_based_extraction
        self.use_card_hover = use_card_hover

        logger.info("Initializing HearthstoneInformationGatheringProvider...")
        if not use_region_based_extraction:
            logger.info("[ABLATION] Region-based extraction DISABLED - using full screenshot")
        if not use_card_hover:
            logger.info("[ABLATION] Card hover DISABLED - skipping card detail gathering")

        # Initialize the vision components
        from agent.provider.vision.hearthstone_vision_processor import HearthstoneVisionProcessor
        from agent.provider.vision.hearthstone_vision_analyzer import HearthstoneVisionAnalyzer

        self.vision_processor = HearthstoneVisionProcessor()
        # Pass separate card LLM for cost-efficient card analysis
        self.vision_analyzer = HearthstoneVisionAnalyzer(
            llm_provider=llm_provider,
            card_llm_provider=card_llm_provider
        )
        self.vision_analyzer.set_vision_processor(self.vision_processor)

        if card_llm_provider and card_llm_provider != llm_provider:
            logger.info("Card analysis will use separate LLM (GPT-4o) for cost efficiency")
        logger.info("HearthstoneInformationGatheringProvider initialized successfully")
    
    def _select_highest_mana_cards(self, playable_cards: List[int], session_dir: str) -> List[int]:
        """
        Select playable cards with the highest mana cost for analysis.
        Only checks cards that can actually be played this turn (max 5).

        Args:
            playable_cards: List of card indices that are playable (have green borders)
            session_dir: Session directory where analysis results are stored

        Returns:
            List of card indices sorted by mana cost (highest first)
            - Returns ALL playable cards if 5 or fewer
            - Returns top 5 highest mana cards if more than 5 playable
        """
        import os
        import glob

        logger.info("\n--- SELECTING PLAYABLE CARDS TO ANALYZE ---")
        logger.info(f"Total playable cards: {len(playable_cards)}, Will analyze: {min(len(playable_cards), 5)}")

        # Read the player analysis to get mana costs
        player_analysis_files = glob.glob(os.path.join(session_dir, "player_analysis_*.txt"))

        if not player_analysis_files:
            logger.warn(f"No player analysis file found, using all {len(playable_cards)} playable cards (max 5)")
            return playable_cards[:min(5, len(playable_cards))]

        # Read the most recent player analysis
        latest_file = max(player_analysis_files, key=os.path.getmtime)

        try:
            with open(latest_file, 'r', encoding='utf-8') as f:
                analysis_text = f.read()

            # Parse mana costs from the cards_in_hand section
            card_mana_costs = {}
            lines = analysis_text.split('\n')
            in_cards_section = False

            for line in lines:
                if 'Cards_in_hand:' in line or 'cards_in_hand' in line:
                    in_cards_section = True
                    continue

                if in_cards_section and 'Card' in line and ':' in line:
                    # Parse lines like "Card 0: Mana cost 3, [green border if playable]"
                    try:
                        # Extract card index
                        card_idx_str = line.split('Card')[1].split(':')[0].strip()
                        card_idx = int(card_idx_str)

                        # Extract mana cost
                        if 'Mana cost' in line or 'mana cost' in line:
                            mana_part = line.lower().split('mana cost')[1].split(',')[0].strip()
                            mana_cost = int(''.join(filter(str.isdigit, mana_part)))
                            card_mana_costs[card_idx] = mana_cost
                            logger.debug(f"Found card {card_idx} with mana cost {mana_cost}")
                    except Exception as e:
                        logger.debug(f"Could not parse line: {line}, error: {e}")
                        continue

                # Stop if we've moved past the cards section
                if in_cards_section and ('Playable' in line or 'playable' in line):
                    break

            # Sort playable cards by mana cost (highest first)
            if card_mana_costs:
                sorted_cards = sorted(
                    [c for c in playable_cards if c in card_mana_costs],
                    key=lambda x: card_mana_costs[x],
                    reverse=True
                )

                # Add any playable cards that weren't parsed (fallback)
                for card in playable_cards:
                    if card not in sorted_cards:
                        sorted_cards.append(card)

                result = sorted_cards[:min(5, len(sorted_cards))]
                logger.info(f"Selected {len(result)} cards by mana cost: {[(idx, card_mana_costs.get(idx, 'unknown')) for idx in result]}")
                return result
            else:
                logger.warn(f"Could not parse mana costs, using all {len(playable_cards)} playable cards (max 5)")
                return playable_cards[:min(5, len(playable_cards))]

        except Exception as e:
            logger.error(f"Error reading player analysis file: {e}")
            logger.warn(f"Falling back to using all {len(playable_cards)} playable cards (max 5)")
            return playable_cards[:min(5, len(playable_cards))]

    def _gather_card_details(self, playable_cards: List[int], card_count: int, session_dir: str, current_mana: str) -> Dict[int, Dict[str, Any]]:
        """
        Gather detailed information about playable cards by hovering over them.
        Includes mana cost verification to filter out cards that can't actually be played.
        """
        from agent.environment.hearthstone.atomic_skills.basic_skills import hover_over_card
        import os
        import time

        if not playable_cards:
            return {}

        # Parse current mana
        try:
            available_mana = int(current_mana.split('/')[0])
        except:
            available_mana = 0

        cards_to_analyze = self._select_highest_mana_cards(playable_cards, session_dir)
        logger.info(f"Analyzing {len(cards_to_analyze)} cards (mana: {available_mana})")

        card_details = {}
        verified_playable = []

        for card_index in cards_to_analyze:
            # Hover over the card
            hover_success = hover_over_card(card_index, card_count)
            if not hover_success:
                logger.debug(f"Failed to hover card {card_index}")
                continue

            time.sleep(0.3)

            # Take screenshot
            from agent.environment.hearthstone.ui_control import HearthstoneUIControl
            ui_control = HearthstoneUIControl()
            tid = time.time()

            try:
                card_screenshot_path = ui_control.take_screenshot(tid)
            except Exception as e:
                logger.debug(f"Screenshot failed for card {card_index}: {e}")
                continue

            # Crop and analyze
            from PIL import Image
            try:
                full_img = Image.open(card_screenshot_path)
                card_crop_coords = (400, 300, 1520, 1080)
                card_cropped = full_img.crop(card_crop_coords)
                card_cropped_path = os.path.join(session_dir, f"card_{card_index}_cropped_{tid}.jpg")
                card_cropped.save(card_cropped_path, quality=95)

                card_analysis = self.vision_analyzer.analyze_card_detail(card_cropped_path, session_dir)

                # MANA COST VERIFICATION: Double-check if card is actually playable
                try:
                    analyzed_mana_cost = int(card_analysis.get('mana_cost', 0))
                except (ValueError, TypeError):
                    analyzed_mana_cost = 0

                if analyzed_mana_cost > available_mana:
                    logger.info(f"  Card {card_index}: {card_analysis.get('card_name', 'Unknown')} - UNPLAYABLE (costs {analyzed_mana_cost}, have {available_mana})")
                    card_analysis['actually_playable'] = False
                else:
                    logger.info(f"  Card {card_index}: {card_analysis.get('card_name', 'Unknown')} ({card_analysis.get('card_type', '?')}) - {analyzed_mana_cost} mana")
                    card_analysis['actually_playable'] = True
                    verified_playable.append(card_index)

                card_details[card_index] = card_analysis

            except Exception as e:
                logger.debug(f"Error processing card {card_index}: {e}")
                continue

            time.sleep(0.2)

        # Move mouse to neutral position
        from agent.gameio.io_env import IOEnvironment
        io_env_final = IOEnvironment()
        io_env_final.mouse_move(960, 540)

        logger.info(f"Card analysis complete: {len(verified_playable)}/{len(card_details)} actually playable")
        time.sleep(0.2)

        return card_details

    @BaseProvider.write
    def __call__(self, *args, **kwargs):
        logger.info("--- Information Gathering ---")

        params = deepcopy(self.memory.working_area)

        # Get the screenshot path
        screenshot_path = params.get(constants.IMAGES_MEM_BUCKET)
        if not screenshot_path:
            screenshot_paths = self.memory.get_recent_history(constants.IMAGES_MEM_BUCKET)
            if screenshot_paths:
                screenshot_path = screenshot_paths[-1]
            else:
                logger.error("No screenshot found")
                return {}

        # STEP 1: Analyze game state (board, opponent, player)
        # Use region-based or full screenshot based on ablation config
        try:
            analysis_results = self.vision_analyzer.analyze_full_game_state(
                screenshot_path,
                use_region_based=self.use_region_based_extraction
            )
        except Exception as e:
            logger.error(f"Vision analysis failed: {e}")
            return {
                "description": "Failed to analyze game state",
                "cards_in_hand": "Unknown",
                "current_mana": "0/0",
                "playable_cards": [],
                "board_state": "Unknown",
                "attackable_minions": [],
                "player_health": "30",
                "opponent_health": "30",
                "other": "null"
            }

        summary = analysis_results.get("summary", {})

        # Format cards in hand
        cards_text = summary.get("cards_in_hand", "")
        cards_formatted = cards_text if cards_text and cards_text != "Unknown" else "Number of cards: 0"

        # Format playable cards
        playable_cards = summary.get("playable_cards", [])
        playable_formatted = f"Cards that can be played: {', '.join(map(str, playable_cards))}" if playable_cards else "Cards that can be played: none"

        # Parse current mana
        current_mana = summary.get("current_mana", "0/0")
        try:
            available_mana = int(current_mana.split('/')[0])
        except:
            available_mana = 0

        # Log game state summary
        logger.info(f"HP: {summary.get('player_health', '?')}/{summary.get('opponent_health', '?')} | Mana: {current_mana} | Cards: {summary.get('card_count', '0')} | Playable: {playable_cards}")

        # STEP 2: Gather detailed card information
        card_details = {}
        session_dir = analysis_results.get("session_dir")
        try:
            card_count = int(summary.get("card_count", "0"))
        except:
            card_count = 0

        # Only gather card details if card hover is enabled (not in ablation mode)
        should_analyze = (
            self.use_card_hover and
            playable_cards and len(playable_cards) > 0 and
            card_count > 0 and session_dir and available_mana > 0
        )

        if should_analyze:
            card_details = self._gather_card_details(playable_cards, card_count, session_dir, current_mana)
        elif not self.use_card_hover:
            logger.info("[ABLATION] Skipping card hover - no detailed card info available")

        import time
        time.sleep(0.1)

        # Format attackable minions
        attackable = summary.get("attackable_minions", [])
        if isinstance(attackable, str):
            attackable_formatted = attackable
        elif attackable:
            attackable_formatted = f"Minions that can attack: {', '.join(map(str, attackable))}"
        else:
            attackable_formatted = "Minions that can attack: none"

        # Filter card_details to only include actually playable cards
        verified_card_details = {}
        for idx, details in card_details.items():
            if details.get('actually_playable', True):  # Default to True for backwards compatibility
                verified_card_details[idx] = details

        # Format card details for the response
        card_details_formatted = self._format_card_details(verified_card_details)

        response = {
            "description": self._format_description(analysis_results),
            "cards_in_hand": cards_formatted,
            "current_mana": summary.get("current_mana", "0/0"),
            "playable_cards": playable_formatted,
            "card_details": card_details_formatted,
            "board_state": self._format_board_state(analysis_results),
            "attackable_minions": attackable_formatted,
            "other": "null"
        }

        # Track which cards have been verified as actually playable
        hovered_card_indices = list(verified_card_details.keys()) if verified_card_details else []

        # Store the detailed analysis in memory
        self.memory.update_info_history({
            "detailed_vision_analysis": analysis_results,
            "vision_summary": response,
            "card_details": verified_card_details,
            "hovered_card_indices": hovered_card_indices,
            "player_health": summary.get("player_health", "30"),
            "opponent_health": summary.get("opponent_health", "30")
        })

        logger.info(f"Attackable minions: {attackable_formatted}")

        del params
        return response

    def _format_card_details(self, card_details: Dict[int, Dict[str, Any]]) -> str:
        """Format card details into a readable string"""
        if not card_details:
            return "No detailed card information available"

        formatted = "Detailed card information:\n"
        for card_index, details in card_details.items():
            formatted += f"\nCard at index {card_index}:\n"
            formatted += f"  Name: {details.get('card_name', 'Unknown')}\n"
            formatted += f"  Type: {details.get('card_type', 'Unknown')}\n"
            formatted += f"  Mana Cost: {details.get('mana_cost', 'Unknown')}\n"
            formatted += f"  Card Text: {details.get('card_text', 'Unknown')}\n"
            if details.get('card_type', '').lower() == 'minion':
                formatted += f"  Attack: {details.get('attack', 'N/A')}\n"
                formatted += f"  Health: {details.get('health', 'N/A')}\n"
            formatted += f"  Rarity: {details.get('rarity', 'Unknown')}\n"

        return formatted

    def _format_description(self, analysis: Dict) -> str:
        """Format the analysis results into a description"""
        logger.debug("Formatting description...")
        summary = analysis.get("summary", {})

        description = f"The image shows a Hearthstone game in progress. "
        description += f"Player has {summary.get('player_health', 'unknown')} health "
        description += f"and {summary.get('current_mana', 'unknown')} mana. "
        description += f"Opponent has {summary.get('opponent_health', 'unknown')} health. "
        
        # Get minion counts
        player_minions = summary.get('player_minions', "")
        opponent_minions = summary.get('opponent_minions', "")
        
        if isinstance(player_minions, str) and "no minions" in player_minions.lower():
            player_count = 0
        elif isinstance(player_minions, list):
            player_count = len(player_minions)
        else:
            player_count = player_minions.count("\n") + 1 if player_minions else 0
            
        if isinstance(opponent_minions, str) and "no minions" in opponent_minions.lower():
            opponent_count = 0
        elif isinstance(opponent_minions, list):
            opponent_count = len(opponent_minions)
        else:
            opponent_count = opponent_minions.count("\n") + 1 if opponent_minions else 0
        
        description += f"Board has {player_count} player minions and {opponent_count} opponent minions. "
        
        # Card count
        card_count = summary.get('card_count', '0')
        description += f"Player has {card_count} cards in hand. "
        
        if summary.get('can_end_turn', False):
            description += "The End Turn button is glowing green, indicating it's the player's turn."
        else:
            description += "The End Turn button is gray."
        
        logger.debug(f"Description: {description}")
        return description
    
    def _format_board_state(self, analysis: Dict) -> str:
        """Format the board state information"""
        logger.debug("Formatting board state...")
        board_info = analysis.get("board_state", {})
        
        player_minions = board_info.get('player_minions', 'No minions')
        opponent_minions = board_info.get('opponent_minions', 'No minions')
        
        # Format the board state properly
        board_desc = f"Player's board: {player_minions}\n"
        board_desc += f"Opponent's board: {opponent_minions}"
        
        logger.debug(f"Board state: {board_desc[:100]}...")
        return board_desc
    
    def _format_description(self, analysis: Dict) -> str:
        """Format the analysis results into a description"""
        logger.debug("Formatting description...")
        summary = analysis.get("summary", {})
        
        description = f"The image shows a Hearthstone game in progress. "
        description += f"Player has {summary.get('player_health', 'unknown')} health "
        description += f"and {summary.get('current_mana', 'unknown')} mana. "
        description += f"Opponent has {summary.get('opponent_health', 'unknown')} health. "
        
        # Get minion counts
        player_minions = summary.get('player_minions', "")
        opponent_minions = summary.get('opponent_minions', "")
        
        if isinstance(player_minions, str) and "no minions" in player_minions.lower():
            player_count = 0
        elif isinstance(player_minions, list):
            player_count = len(player_minions)
        else:
            player_count = player_minions.count("\n") + 1 if player_minions else 0
            
        if isinstance(opponent_minions, str) and "no minions" in opponent_minions.lower():
            opponent_count = 0
        elif isinstance(opponent_minions, list):
            opponent_count = len(opponent_minions)
        else:
            opponent_count = opponent_minions.count("\n") + 1 if opponent_minions else 0
        
        description += f"Board has {player_count} player minions and {opponent_count} opponent minions. "
        
        # Card count
        card_count = summary.get('card_count', '0')
        description += f"Player has {card_count} cards in hand. "
        
        if summary.get('can_end_turn', False):
            description += "The End Turn button is glowing green, indicating it's the player's turn."
        else:
            description += "The End Turn button is gray."
        
        logger.debug(f"Description: {description}")
        return description
    
    def _format_board_state(self, analysis: Dict) -> str:
        """Format the board state information"""
        logger.debug("Formatting board state...")
        board_info = analysis.get("board_state", {})
        
        player_minions = board_info.get('player_minions', 'No minions')
        opponent_minions = board_info.get('opponent_minions', 'No minions')
        
        # Format the board state properly
        board_desc = f"Player's board: {player_minions}\n"
        board_desc += f"Opponent's board: {opponent_minions}"
        
        logger.debug(f"Board state: {board_desc[:100]}...")
        return board_desc