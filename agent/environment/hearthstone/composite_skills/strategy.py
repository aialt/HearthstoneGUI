import time
from agent.config import Config
from agent.log import Logger
from agent.gameio.io_env import IOEnvironment
from agent.environment.hearthstone.skill_registry import register_skill
from agent.environment.hearthstone.atomic_skills.basic_skills import (
    play_card, 
    end_turn, 
    use_hero_power, 
    target_minion, 
    target_hero, 
    detect_playable_cards,
    get_game_state
)

config = Config()
logger = Logger()
io_env = IOEnvironment()


@register_skill("play_highest_mana_card")
def play_highest_mana_card():
    """
    Automatically plays the card with the highest mana cost that can be played 
    with the current available mana.
    """
    logger.write("Finding highest mana card to play...")
    
    # Get current game state
    game_state = get_game_state()
    
    # Check if we have playable cards
    if not game_state["playable_cards"]:
        logger.write("No playable cards found!")
        return False
    
    # Sort playable cards by mana cost (descending)
    playable_cards = sorted(game_state["playable_cards"], 
                           key=lambda card: card["mana_cost"], 
                           reverse=True)
    
    # Get the highest mana cost card
    best_card = playable_cards[0]
    
    logger.write(f"Playing card at position {best_card['position']} with mana cost {best_card['mana_cost']}")
    
    # Play the card
    return play_card(best_card["position"])


@register_skill("play_optimal_turn")
def play_optimal_turn():
    """
    Plays an optimal turn by playing as many cards as possible, 
    starting with the highest mana cost cards.
    """
    logger.write("Playing optimal turn...")
    
    # Keep track of how many cards we've played
    cards_played = 0
    
    # Continue playing cards until we can't play any more
    while True:
        # Get current game state
        game_state = get_game_state()
        
        # If no more playable cards, break
        if not game_state["playable_cards"]:
            logger.write("No more playable cards")
            break
        
        # Play the highest mana cost card
        result = play_highest_mana_card()
        
        if result:
            cards_played += 1
            logger.write(f"Played card #{cards_played}")
            # Wait for animations
            time.sleep(1.5)
        else:
            # Failed to play a card, so break
            logger.write("Failed to play card")
            break
    
    # Use hero power if we haven't played many cards (likely have mana left)
    if cards_played < 2:
        logger.write("Attempting to use hero power...")
        use_hero_power()
    
    # End the turn
    logger.write("Ending turn")
    end_turn()
    
    return cards_played


@register_skill("play_targeted_card")
def play_targeted_card(card_position, target_type, target_position):
    """
    Plays a card from hand that requires a target, selecting the specified target.
    
    Parameters:
    - card_position: Integer from 0 to 9, representing the position of the card in hand
    - target_type: String indicating the type of target ("enemy_minion", "friendly_minion", "enemy_hero", "friendly_hero")
    - target_position: For minions, the position of the minion (0-6). Ignored for heroes.
    """
    logger.write(f"Playing targeted card at position {card_position} targeting {target_type} at position {target_position}")
    
    # Calculate target position
    if target_type == "enemy_minion":
        target_coords = target_minion(target_position, is_enemy=True)
    elif target_type == "friendly_minion":
        target_coords = target_minion(target_position, is_enemy=False)
    elif target_type == "enemy_hero":
        target_coords = target_hero(is_enemy=True)
    elif target_type == "friendly_hero":
        target_coords = target_hero(is_enemy=False)
    else:
        logger.write(f"Unknown target type: {target_type}")
        return False
    
    # Play the card with target
    return play_card(card_position, target_coords)


@register_skill("mulligan_cards")
def mulligan_cards(positions_to_replace=None):
    """
    Handles the mulligan phase at the start of the game.
    
    Parameters:
    - positions_to_replace: List of card positions to replace (0-indexed)
                           If None, will automatically choose which cards to mulligan
    """
    logger.write("Handling mulligan phase...")
    
    if positions_to_replace is None:
        # Auto-mulligan strategy: replace cards with high mana cost
        # Get a screenshot to analyze the starting hand
        game_state = get_game_state()
        cards_in_hand = game_state["cards_info"]
        
        # Replace cards with mana cost > 3 (common mulligan strategy)
        positions_to_replace = [
            card["position"] for card in cards_in_hand 
            if card["mana_cost"] > 3
        ]
    
    # Click on each card to be replaced
    for position in positions_to_replace:
        # Calculate card position
        card_x = int(config.DEFAULT_ENV_RESOLUTION[0] * (0.3 + position * 0.15))
        card_y = int(config.DEFAULT_ENV_RESOLUTION[1] * 0.5)
        
        logger.write(f"Replacing card at position {position}")
        
        # Click the card
        io_env.mouse_move(card_x, card_y, duration=0.3)
        time.sleep(0.2)
        io_env.mouse_click_button("left", clicks=1)
        time.sleep(0.2)
    
    # Click the confirm button
    confirm_x = int(config.DEFAULT_ENV_RESOLUTION[0] * 0.5)
    confirm_y = int(config.DEFAULT_ENV_RESOLUTION[1] * 0.7)
    
    io_env.mouse_move(confirm_x, confirm_y, duration=0.3)
    time.sleep(0.2)
    io_env.mouse_click_button("left", clicks=1)
    
    return True


__all__ = [
    "play_highest_mana_card",
    "play_optimal_turn",
    "play_targeted_card",
    "mulligan_cards"
]