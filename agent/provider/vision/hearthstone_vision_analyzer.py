
import json
import os
import time
from typing import Dict, List, Any
from copy import deepcopy

from agent.config import Config
from agent.log import Logger
from agent.provider.base import BaseProvider
from agent.utils.json_utils import parse_semi_formatted_text
from agent import constants

config = Config()
logger = Logger()


class HearthstoneVisionAnalyzer(BaseProvider):
    """
    Analyzes cropped Hearthstone screenshots using GPT-4V to extract game state information.

    Supports separate LLMs for different tasks:
    - card_llm_provider: For individual card analysis (hover cards) - can use cheaper model
    - llm_provider: For board/game state analysis - uses the experiment's test LLM
    """

    def __init__(self, llm_provider: Any, card_llm_provider: Any = None):
        """
        Initialize the vision analyzer.

        Args:
            llm_provider: LLM for board/game state analysis (test LLM)
            card_llm_provider: LLM for individual card analysis (defaults to llm_provider if not set)
        """
        super(HearthstoneVisionAnalyzer, self).__init__()
        self.llm_provider = llm_provider
        # Use separate card LLM if provided (e.g., GPT-4o for cost efficiency)
        self.card_llm_provider = card_llm_provider if card_llm_provider else llm_provider
        self.vision_processor = None
        self.analysis_results_dir = None
        self._setup_results_directory()

        if card_llm_provider and card_llm_provider != llm_provider:
            logger.info("Using separate LLM for card analysis (cost optimization enabled)")
    
    def _setup_results_directory(self):
        """Create directory for saving analysis results"""
        self.analysis_results_dir = os.path.join(config.work_dir, 'hearthstone_analysis', 'analysis_results')
        os.makedirs(self.analysis_results_dir, exist_ok=True)
        logger.info(f"Analysis results directory: {self.analysis_results_dir}")
    
    def set_vision_processor(self, processor):
        """Set the vision processor for cropping screenshots"""
        self.vision_processor = processor
    
    def _save_analysis_result(self, region_name: str, image_path: str, raw_response: str, 
                             parsed_response: Dict, session_dir: str = None):
        """
        Save the analysis result to a text file for debugging.
        
        Args:
            region_name: Name of the analyzed region
            image_path: Path to the analyzed image
            raw_response: Raw text response from LLM
            parsed_response: Parsed response dictionary
            session_dir: Session directory for this analysis
        """
        timestamp = str(int(time.time() * 1000))
        
        # Use session directory if provided, otherwise use the main results directory
        save_dir = session_dir if session_dir else self.analysis_results_dir
        
        # Create filename for this analysis
        result_filename = f"{region_name}_analysis_{timestamp}.txt"
        result_path = os.path.join(save_dir, result_filename)
        
        # Prepare content to save
        content = f"""=====================================
HEARTHSTONE VISION ANALYSIS RESULT
=====================================
Timestamp: {timestamp}
Region: {region_name}
Image: {image_path}
=====================================

RAW LLM RESPONSE:
-----------------
{raw_response}

PARSED RESPONSE:
----------------
{json.dumps(parsed_response, indent=2)}

=====================================
END OF ANALYSIS
=====================================
"""
        
        # Save to file
        with open(result_path, 'w', encoding='utf-8') as f:
            f.write(content)
        
        logger.info(f"Saved analysis result: {result_path}")
        return result_path
    
    def analyze_board(self, board_image_path: str, session_dir: str = None) -> Dict[str, Any]:
        """Analyze the board region to identify minions and end turn button state"""
        logger.debug(f"Analyzing board: {board_image_path}")
        
        template = """You are analyzing a cropped section of a Hearthstone game showing the game board.

<$image_introduction$>

This image shows:
- The central game board with minions
- Player's minions on the bottom half
- Opponent's minions on the top half
- The End Turn button on the right side

CRITICAL: Pay close attention to minion borders!
- Minions with a GLOWING GREEN BORDER can attack this turn
- Minions with a DARK/GRAY appearance or NO green border CANNOT attack (summoning sickness, already attacked, or frozen)

Please analyze and provide:
1. Player minions: List each minion from left to right with their attack/health values
2. Opponent minions: List each minion from left to right with their attack/health values
3. End turn button: Is it glowing green (player's turn) or gray (opponent's turn)?
4. Attackable minions: ONLY list minions that have a GLOWING GREEN BORDER around them - these are the ONLY minions that can attack this turn!

You should only respond in the format described below.
Player_minions:
List of minions with stats (from left: index 0, 1, 2...)

Opponent_minions:
List of minions with stats (from left: index 0, 1, 2...)

End_turn_button_state:
Glowing/Not glowing

Attackable_minions:
ONLY list minion indices that have a GREEN GLOWING BORDER (e.g., "0, 2" or "none" if no minions have green borders). Minions without green borders CANNOT attack!"""

        params = {
            constants.IMAGES_INPUT_TAG_NAME: [{
                constants.IMAGE_INTRO_TAG_NAME: "This is the game board showing minions and the end turn button.",
                constants.IMAGE_PATH_TAG_NAME: board_image_path,
                constants.IMAGE_ASSISTANT_TAG_NAME: ""
            }]
        }
        
        messages = self.llm_provider.assemble_prompt(template_str=template, params=params)
        response, _ = self.llm_provider.create_completion(messages)

        parsed_response = parse_semi_formatted_text(response)
        logger.debug(f"Board LLM response:\n{response}")

        # Save the analysis result
        self._save_analysis_result("board", board_image_path, response, parsed_response, session_dir)

        return parsed_response

    def analyze_opponent(self, opponent_image_path: str, session_dir: str = None) -> Dict[str, Any]:
        """Analyze the opponent region to get health and hero information"""
        logger.debug(f"Analyzing opponent: {opponent_image_path}")
        
        template = """You are analyzing a cropped section of a Hearthstone game showing the opponent's hero.

<$image_introduction$>

This image shows:
- The opponent's hero portrait
- Their current health (red number)
- Their armor value (gray number, if any)
- Their hero power button

Please analyze and provide:
1. Opponent's current health
2. Opponent's armor (0 if none visible)
3. Hero power status (available/used)

You should only respond in the format described below.
Opponent_health:
Number

Opponent_armor:
Number

Hero_power_available:
Yes/No"""

        params = {
            constants.IMAGES_INPUT_TAG_NAME: [{
                constants.IMAGE_INTRO_TAG_NAME: "This is the opponent's hero area.",
                constants.IMAGE_PATH_TAG_NAME: opponent_image_path,
                constants.IMAGE_ASSISTANT_TAG_NAME: ""
            }]
        }
        
        messages = self.llm_provider.assemble_prompt(template_str=template, params=params)
        response, _ = self.llm_provider.create_completion(messages)

        parsed_response = parse_semi_formatted_text(response)
        logger.debug(f"Opponent LLM response:\n{response}")

        # Save the analysis result
        self._save_analysis_result("opponent", opponent_image_path, response, parsed_response, session_dir)

        return parsed_response

    def analyze_player(self, player_image_path: str, session_dir: str = None) -> Dict[str, Any]:
        """Analyze the player region to get health, mana, and hand information"""
        logger.debug(f"Analyzing player: {player_image_path}")
        
        template = """You are analyzing a cropped section of a Hearthstone game showing the player's area.

<$image_introduction$>

This image shows:
- The player's hand of cards at the bottom
- The player's hero portrait with health
- Mana crystals (blue gems showing X/Y format)
- Each card's mana cost (number in top-left corner)

Please analyze and provide:
1. Player's current health
2. Player's armor (0 if none)
3. Current mana (available/total, e.g., "3/5")
4. Cards in hand: Count and describe each card from left to right
5. Playable cards: Which cards have a green glowing border (can be played with current mana)

You should only respond in the format described below.
Player_health:
Number

Player_armor:
Number

Current_mana:
X/Y (available/total)

Cards_in_hand:
Total count: X
Card 0: Mana cost X, [green border if playable]
Card 1: Mana cost X, [green border if playable]
...

Playable_card_indices:
List of indices (0, 2, 3) or "none" if no cards are playable"""

        params = {
            constants.IMAGES_INPUT_TAG_NAME: [{
                constants.IMAGE_INTRO_TAG_NAME: "This is the player's area showing health, mana, and hand.",
                constants.IMAGE_PATH_TAG_NAME: player_image_path,
                constants.IMAGE_ASSISTANT_TAG_NAME: ""
            }]
        }
        
        messages = self.llm_provider.assemble_prompt(template_str=template, params=params)
        response, _ = self.llm_provider.create_completion(messages)

        parsed_response = parse_semi_formatted_text(response)
        logger.debug(f"Player LLM response:\n{response}")

        # Save the analysis result
        self._save_analysis_result("player", player_image_path, response, parsed_response, session_dir)

        return parsed_response

    def analyze_card_detail(self, card_image_path: str, session_dir: str = None) -> Dict[str, Any]:
        """Analyze a hovered card to extract detailed information about it"""
        logger.debug(f"Analyzing card detail: {card_image_path}")

        template = """You are analyzing a cropped section of a Hearthstone game showing a card that has been hovered over.

<$image_introduction$>

This image shows a detailed view of a single Hearthstone card. Please analyze and provide:
1. Card name
2. Card type: Is this a minion, spell, weapon, or hero card?
3. Mana cost: The number in the top-left blue crystal
4. Card text/effects: What does this card do? Describe any special effects, abilities, or keywords (Taunt, Divine Shield, Battlecry, Deathrattle, etc.)
5. For minions only: Attack and Health values (the numbers at the bottom)
6. Card rarity: Common, Rare, Epic, or Legendary (indicated by the gem color in the center)

You should only respond in the format described below.
Card_name:
The name of the card

Card_type:
Minion/Spell/Weapon/Hero

Mana_cost:
Number

Card_text:
Description of what the card does and its effects

Attack:
Number (or N/A if not a minion)

Health:
Number (or N/A if not a minion)

Rarity:
Common/Rare/Epic/Legendary"""

        params = {
            constants.IMAGES_INPUT_TAG_NAME: [{
                constants.IMAGE_INTRO_TAG_NAME: "This is a detailed view of a Hearthstone card.",
                constants.IMAGE_PATH_TAG_NAME: card_image_path,
                constants.IMAGE_ASSISTANT_TAG_NAME: ""
            }]
        }

        # Use card_llm_provider for individual card analysis
        messages = self.card_llm_provider.assemble_prompt(template_str=template, params=params)
        response, _ = self.card_llm_provider.create_completion(messages)

        parsed_response = parse_semi_formatted_text(response)
        logger.debug(f"Card detail LLM response:\n{response}")

        # Save the analysis result
        self._save_analysis_result("card_detail", card_image_path, response, parsed_response, session_dir)

        return parsed_response

    def analyze_full_screenshot_direct(self, screenshot_path: str) -> Dict[str, Any]:
        """
        Analyze a full screenshot directly without cropping into regions.
        Used for the no_regions ablation experiment.
        """
        logger.info("Analyzing FULL screenshot directly (no region cropping)...")

        # Create session directory
        timestamp = str(int(time.time() * 1000))
        session_dir = os.path.join(self.analysis_results_dir, f"full_screenshot_session_{timestamp}")
        os.makedirs(session_dir, exist_ok=True)

        template = """You are analyzing a full Hearthstone game screenshot. Please extract all game state information.

<$image_introduction$>

This image shows a complete Hearthstone game in progress. Please analyze and provide:

1. OPPONENT INFO:
   - Opponent's current health (number on the hero portrait)
   - Opponent's armor (if any)
   - Hero power status (available/used)

2. PLAYER INFO:
   - Player's current health
   - Player's armor (if any)
   - Current mana (X/Y format, e.g., "3/5")
   - Cards in hand: Count each card from left to right (index 0, 1, 2...)
   - For each card, note if it has a green glowing border (playable)

3. BOARD STATE:
   - Player minions: List each from left (index 0) to right with attack/health stats
   - Opponent minions: List each from left (index 0) to right with attack/health stats
   - For player minions, note which have GREEN GLOWING BORDER (can attack this turn)

4. END TURN BUTTON:
   - Is it glowing green (player's turn) or gray (opponent's turn)?

IMPORTANT:
- Only minions with GREEN GLOWING BORDER can attack
- Only cards with GREEN GLOWING BORDER can be played
- Provide exact numbers for health, mana, attack, etc.

You should only respond in the format described below.

Opponent_health:
Number

Opponent_armor:
Number

Player_health:
Number

Player_armor:
Number

Current_mana:
X/Y (available/total)

Cards_in_hand:
Total count: X
Card 0: Mana cost X, [green border if playable]
Card 1: Mana cost X, [green border if playable]
...

Playable_card_indices:
List of indices (0, 2, 3) or "none"

Player_minions:
List of minions with stats (from left: index 0, 1, 2...)

Opponent_minions:
List of minions with stats (from left: index 0, 1, 2...)

Attackable_minions:
List of minion indices with GREEN BORDER or "none"

End_turn_button_state:
Glowing/Not glowing"""

        params = {
            constants.IMAGES_INPUT_TAG_NAME: [{
                constants.IMAGE_INTRO_TAG_NAME: "This is a full Hearthstone game screenshot.",
                constants.IMAGE_PATH_TAG_NAME: screenshot_path,
                constants.IMAGE_ASSISTANT_TAG_NAME: ""
            }]
        }

        messages = self.llm_provider.assemble_prompt(template_str=template, params=params)
        response, _ = self.llm_provider.create_completion(messages)

        parsed_response = parse_semi_formatted_text(response)
        logger.debug(f"Full screenshot LLM response:\n{response}")

        # Save the analysis result
        self._save_analysis_result("full_screenshot", screenshot_path, response, parsed_response, session_dir)

        # Parse cards in hand to extract count
        cards_text = parsed_response.get("cards_in_hand", "")
        card_count = "0"
        if "Total count:" in cards_text:
            try:
                card_count = cards_text.split("Total count:")[1].split("\n")[0].strip()
            except:
                card_count = "0"

        # Parse playable cards
        playable_text = parsed_response.get("playable_card_indices", "none")
        playable_cards = []
        if playable_text and playable_text.lower() != "none":
            try:
                playable_text = playable_text.strip("[]")
                if playable_text:
                    playable_cards = [int(x.strip()) for x in playable_text.split(",") if x.strip().isdigit()]
            except:
                playable_cards = []

        # Parse attackable minions
        attackable_text = parsed_response.get("attackable_minions", "none")
        attackable_minions = []
        if attackable_text and attackable_text.lower() != "none":
            try:
                attackable_text = str(attackable_text).strip("[]")
                if attackable_text:
                    attackable_minions = [int(x.strip()) for x in attackable_text.split(",") if x.strip().isdigit()]
            except:
                attackable_minions = []

        # Build combined analysis (mimicking the region-based structure)
        combined_analysis = {
            "board_state": {
                "player_minions": parsed_response.get("player_minions", "No minions"),
                "opponent_minions": parsed_response.get("opponent_minions", "No minions"),
                "end_turn_button_state": parsed_response.get("end_turn_button_state", "unknown"),
                "attackable_minions": attackable_minions
            },
            "opponent_state": {
                "opponent_health": parsed_response.get("opponent_health", "30"),
                "opponent_armor": parsed_response.get("opponent_armor", "0"),
            },
            "player_state": {
                "player_health": parsed_response.get("player_health", "30"),
                "player_armor": parsed_response.get("player_armor", "0"),
                "current_mana": parsed_response.get("current_mana", "0/0"),
                "cards_in_hand": cards_text,
                "playable_card_indices": playable_text
            },
            "processed_images": {"original": screenshot_path},
            "session_dir": session_dir,
            "timestamp": timestamp,
            "summary": {
                "player_health": parsed_response.get("player_health", "30"),
                "opponent_health": parsed_response.get("opponent_health", "30"),
                "current_mana": parsed_response.get("current_mana", "0/0"),
                "cards_in_hand": cards_text,
                "card_count": card_count,
                "playable_cards": playable_cards,
                "player_minions": parsed_response.get("player_minions", ""),
                "opponent_minions": parsed_response.get("opponent_minions", ""),
                "attackable_minions": attackable_minions,
                "can_end_turn": "glowing" in str(parsed_response.get("end_turn_button_state", "")).lower()
            },
            "ablation_mode": "full_screenshot"  # Tag for analysis
        }

        logger.info(f"Full screenshot analysis complete. Session: {session_dir}")
        return combined_analysis

    def analyze_full_game_state(self, screenshot_path: str, use_region_based: bool = True) -> Dict[str, Any]:
        """
        Analyze a full screenshot.

        Args:
            screenshot_path: Path to the screenshot
            use_region_based: If True, crop into regions. If False, analyze full screenshot directly.
        """
        if not use_region_based:
            return self.analyze_full_screenshot_direct(screenshot_path)

        logger.info("Analyzing game state with region-based extraction...")

        if not self.vision_processor:
            raise ValueError("Vision processor not set. Call set_vision_processor first.")

        # Process the screenshot into cropped regions
        processed = self.vision_processor.process_screenshot_for_analysis(screenshot_path)
        cropped_images = processed["cropped_images"]
        session_dir = processed.get("session_dir")
        timestamp = processed.get("timestamp")

        # Analyze each region
        board_analysis = self.analyze_board(cropped_images["board"], session_dir)
        opponent_analysis = self.analyze_opponent(cropped_images["opponent"], session_dir)
        player_analysis = self.analyze_player(cropped_images["player"], session_dir)

        # Combine results
        combined_analysis = {
            "board_state": board_analysis,
            "opponent_state": opponent_analysis,
            "player_state": player_analysis,
            "processed_images": cropped_images,
            "session_dir": session_dir,
            "timestamp": timestamp
        }
        try:
            # Parse cards in hand to extract count and indices
            cards_text = player_analysis.get("cards_in_hand", "")
            card_count = "0"
            if "Total count:" in cards_text:
                try:
                    card_count = cards_text.split("Total count:")[1].split("\n")[0].strip()
                    logger.debug(f"Extracted card count: {card_count}")
                except:
                    card_count = "0"
                    logger.error("Failed to extract card count")
            
            # Parse playable cards
            playable_text = player_analysis.get("playable_card_indices", "none")
            playable_cards = []
            if playable_text and playable_text.lower() != "none":
                try:
                    # Handle formats like "0, 2, 3" or "[0, 2, 3]"
                    playable_text = playable_text.strip("[]")
                    if playable_text:
                        playable_cards = [int(x.strip()) for x in playable_text.split(",") if x.strip().isdigit()]
                    logger.debug(f"Extracted playable cards: {playable_cards}")
                except:
                    playable_cards = []
                    logger.error("Failed to extract playable cards")
            
            summary = {
                "player_health": player_analysis.get("player_health", "Unknown"),
                "opponent_health": opponent_analysis.get("opponent_health", "Unknown"),
                "current_mana": player_analysis.get("current_mana", "Unknown"),
                "cards_in_hand": cards_text,
                "card_count": card_count,
                "playable_cards": playable_cards,
                "player_minions": board_analysis.get("player_minions", []),
                "opponent_minions": board_analysis.get("opponent_minions", []),
                "attackable_minions": board_analysis.get("attackable_minions", []),
                "can_end_turn": "glowing" in str(board_analysis.get("end_turn_button_state", "")).lower()
            }
            
            combined_analysis["summary"] = summary
            
            # Save the complete analysis summary
            summary_filename = f"complete_analysis_{timestamp}.json"
            summary_path = os.path.join(session_dir, summary_filename)
            
            complete_data = {
                "timestamp": timestamp,
                "original_screenshot": screenshot_path,
                "session_directory": session_dir,
                "individual_analyses": {
                    "board": board_analysis,
                    "opponent": opponent_analysis,
                    "player": player_analysis
                },
                "summary": summary,
                "cropped_image_paths": cropped_images
            }
            
            with open(summary_path, 'w', encoding='utf-8') as f:
                json.dump(complete_data, f, indent=2)

            # Also save a human-readable summary
            readable_summary_path = os.path.join(session_dir, f"summary_{timestamp}.txt")
            with open(readable_summary_path, 'w', encoding='utf-8') as f:
                f.write("HEARTHSTONE GAME STATE ANALYSIS SUMMARY\n")
                f.write(f"Timestamp: {timestamp}\n\n")
                f.write(f"Player Health: {summary['player_health']}\n")
                f.write(f"Opponent Health: {summary['opponent_health']}\n")
                f.write(f"Current Mana: {summary['current_mana']}\n")
                f.write(f"Cards in Hand: {summary['card_count']}\n")
                f.write(f"Playable Cards: {summary['playable_cards']}\n")
                f.write(f"Attackable Minions: {summary['attackable_minions']}\n")

            logger.debug(f"Analysis saved to: {session_dir}")

        except Exception as e:
            logger.error(f"Error creating summary: {e}")
            combined_analysis["summary"] = {}

        return combined_analysis