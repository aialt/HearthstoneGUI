from agent.config import Config
from agent.log import Logger
from agent.gameio.io_env import IOEnvironment
from agent.environment.hearthstone.skill_registry import register_skill
import time

config = Config()
logger = Logger()
io_env = IOEnvironment()

CARD_POSITIONS = {
    # 1 card in hand
    1: [{"index": 0, "position": (922, 1000)}],
    
    # 2 cards in hand
    2: [
        {"index": 0, "position": (849, 1000)},
        {"index": 1, "position": (987, 1000)}
    ],
    
    # 3 cards in hand
    3: [
        {"index": 0, "position": (787, 1000)},
        {"index": 1, "position": (916, 1000)},
        {"index": 2, "position": (1053, 1000)}
    ],
    
    # 4 cards in hand
    4: [
        {"index": 0, "position": (721, 1000)},
        {"index": 1, "position": (850, 1000)},
        {"index": 2, "position": (980, 1000)},
        {"index": 3, "position": (1120, 1000)}
    ],
    
    # 5 cards in hand
    5: [
        {"index": 0, "position": (713, 1000)},
        {"index": 1, "position": (816, 1000)},
        {"index": 2, "position": (922, 1000)},
        {"index": 3, "position": (1024, 1000)},
        {"index": 4, "position": (1139, 1000)}
    ],
    
    # 6 cards in hand
    6: [
        {"index": 0, "position": (690, 1000)},
        {"index": 1, "position": (785, 1000)},
        {"index": 2, "position": (862, 1000)},
        {"index": 3, "position": (960, 1000)},
        {"index": 4, "position": (1050, 1000)},
        {"index": 5, "position": (1144, 1000)}
    ],
    
    # 7 cards in hand
    7: [
        {"index": 0, "position": (650, 1000)},
        {"index": 1, "position": (740, 1000)},
        {"index": 2, "position": (830, 1000)},
        {"index": 3, "position": (920, 1000)},
        {"index": 4, "position": (1010, 1000)},
        {"index": 5, "position": (1100, 1000)},
        {"index": 6, "position": (1190, 1000)}
    ],
    
    # 8 cards in hand
    8: [
        {"index": 0, "position": (620, 1000)},
        {"index": 1, "position": (700, 1000)},
        {"index": 2, "position": (780, 1000)},
        {"index": 3, "position": (860, 1000)},
        {"index": 4, "position": (940, 1000)},
        {"index": 5, "position": (1020, 1000)},
        {"index": 6, "position": (1100, 1000)},
        {"index": 7, "position": (1180, 1000)}
    ],
    
    # 9 cards in hand
    9: [
        {"index": 0, "position": (590, 1000)},
        {"index": 1, "position": (665, 1000)},
        {"index": 2, "position": (740, 1000)},
        {"index": 3, "position": (815, 1000)},
        {"index": 4, "position": (890, 1000)},
        {"index": 5, "position": (965, 1000)},
        {"index": 6, "position": (1040, 1000)},
        {"index": 7, "position": (1115, 1000)},
        {"index": 8, "position": (1190, 1000)}
    ],
    
    # 10 cards in hand (maximum)
    10: [
        {"index": 0, "position": (560, 1000)},
        {"index": 1, "position": (630, 1000)},
        {"index": 2, "position": (700, 1000)},
        {"index": 3, "position": (770, 1000)},
        {"index": 4, "position": (840, 1000)},
        {"index": 5, "position": (910, 1000)},
        {"index": 6, "position": (980, 1000)},
        {"index": 7, "position": (1050, 1000)},
        {"index": 8, "position": (1120, 1000)},
        {"index": 9, "position": (1190, 1000)}
    ]
}

# Player's board coordinates (up to 7 minions)
PLAYER_BOARD_POSITIONS = {
    # 1 minion on board
    1: [{"index": 0, "position": (960, 581)}],
    
    # 2 minions on board
    2: [
        {"index": 0, "position": (887, 581)},
        {"index": 1, "position": (1027, 581)}
    ],
    
    # 3 minions on board
    3: [
        {"index": 0, "position": (817, 581)},
        {"index": 1, "position": (960, 581)},
        {"index": 2, "position": (1096, 581)}
    ],
    
    # 4 minions on board
    4: [
        {"index": 0, "position": (750, 581)},
        {"index": 1, "position": (893, 581)},
        {"index": 2, "position": (1032, 581)},
        {"index": 3, "position": (1168, 581)}
    ],
    
    # 5 minions on board
    5: [
        {"index": 0, "position": (690, 581)},
        {"index": 1, "position": (820, 581)},
        {"index": 2, "position": (960, 581)},
        {"index": 3, "position": (1100, 581)},
        {"index": 4, "position": (1230, 581)}
    ],
    
    # 6 minions on board
    6: [
        {"index": 0, "position": (630, 581)},
        {"index": 1, "position": (760, 581)},
        {"index": 2, "position": (890, 581)},
        {"index": 3, "position": (1020, 581)},
        {"index": 4, "position": (1150, 581)},
        {"index": 5, "position": (1280, 581)}
    ],
    
    # 7 minions on board (maximum)
    7: [
        {"index": 0, "position": (580, 581)},
        {"index": 1, "position": (700, 581)},
        {"index": 2, "position": (820, 581)},
        {"index": 3, "position": (960, 581)},
        {"index": 4, "position": (1080, 581)},
        {"index": 5, "position": (1200, 581)},
        {"index": 6, "position": (1320, 581)}
    ]
}

# Opponent board positions (enemy minions) - mirrored above player board
OPPONENT_BOARD_POSITIONS = {
    # 1 minion on opponent board
    1: [{"index": 0, "position": (960, 355)}],

    # 2 minions on opponent board
    2: [
        {"index": 0, "position": (887, 355)},
        {"index": 1, "position": (1027, 355)}
    ],

    # 3 minions on opponent board
    3: [
        {"index": 0, "position": (817, 355)},
        {"index": 1, "position": (960, 355)},
        {"index": 2, "position": (1096, 355)}
    ],

    # 4 minions on opponent board
    4: [
        {"index": 0, "position": (750, 355)},
        {"index": 1, "position": (893, 355)},
        {"index": 2, "position": (1032, 355)},
        {"index": 3, "position": (1168, 355)}
    ],

    # 5 minions on opponent board
    5: [
        {"index": 0, "position": (690, 355)},
        {"index": 1, "position": (820, 355)},
        {"index": 2, "position": (960, 355)},
        {"index": 3, "position": (1100, 355)},
        {"index": 4, "position": (1230, 355)}
    ],

    # 6 minions on opponent board
    6: [
        {"index": 0, "position": (630, 355)},
        {"index": 1, "position": (760, 355)},
        {"index": 2, "position": (890, 355)},
        {"index": 3, "position": (1020, 355)},
        {"index": 4, "position": (1150, 355)},
        {"index": 5, "position": (1280, 355)}
    ],

    # 7 minions on opponent board (maximum)
    7: [
        {"index": 0, "position": (580, 355)},
        {"index": 1, "position": (700, 355)},
        {"index": 2, "position": (820, 355)},
        {"index": 3, "position": (960, 355)},
        {"index": 4, "position": (1080, 355)},
        {"index": 5, "position": (1200, 355)},
        {"index": 6, "position": (1320, 355)}
    ]
}

# Board position for playing cards
BOARD_POSITION = (960, 600)

# End turn button position
END_TURN_BUTTON_POSITION = (1555, 490)

# Opponent hero position
OPPONENT_HERO_POSITION = (950, 128)

# Player hero position
PLAYER_HERO_POSITION = (950, 820)

# Hero power button position
HERO_POWER_POSITION = (1150, 820)


@register_skill("view_game_state")
def view_game_state():
    """
    Analyzes the current game state - mainly for information gathering.
    This function doesn't perform any actions but is used to indicate
    that the AI should analyze the current game state.
    """
    logger.write("Viewing current game state...")
    # This function doesn't perform any actions but serves as a marker
    # for the information gathering step
    pass


def determine_spell_target_type(card_text: str, card_type: str) -> str:
    """
    Analyzes card text to determine what type of target the spell needs.

    Parameters:
    - card_text: The text description of the card
    - card_type: The type of card (Minion, Spell, Weapon, etc.)

    Returns:
    - 'no_target': Spell doesn't need a target (AoE, self-buff, etc.)
    - 'enemy_minion': Needs to target an enemy minion
    - 'friendly_minion': Needs to target a friendly minion
    - 'any_minion': Can target any minion
    - 'enemy_hero': Targets enemy hero (or any enemy character)
    - 'board': Just needs to be played to the board (minions)
    """
    if not card_text:
        card_text = ""

    card_text_lower = card_text.lower()

    # If it's not a spell, it goes to the board
    if card_type.lower() != 'spell':
        return 'board'

    # Check for no-target spells (AoE, global effects, draw, summon, secrets)
    no_target_keywords = [
        'all minions',
        'all enemy minions',
        'all friendly minions',
        'all characters',
        'draw a card',
        'draw cards',
        'summon',
        'gain armor',
        'restore health to your hero',
        'deal damage to all',
        'destroy all',
        'secret:',  # Secrets don't need targeting
        'discover',
        'add a random',
        'your hero',
        'equip',
    ]

    for keyword in no_target_keywords:
        if keyword in card_text_lower:
            logger.debug(f"Detected no-target spell (keyword: '{keyword}')")
            return 'no_target'

    # Check for explicit friendly-only targeting
    if 'friendly minion' in card_text_lower and 'enemy' not in card_text_lower:
        logger.debug("Detected friendly minion targeting spell")
        return 'friendly_minion'

    # Check for explicit enemy minion targeting
    if 'enemy minion' in card_text_lower and 'character' not in card_text_lower:
        logger.debug("Detected enemy minion targeting spell")
        return 'enemy_minion'

    # Check for "a minion" targeting (any minion)
    if ('a minion' in card_text_lower or 'target minion' in card_text_lower) and 'all' not in card_text_lower:
        logger.debug("Detected any minion targeting spell")
        return 'any_minion'

    # Direct damage spells - these ALWAYS need a target!
    # Examples: "Deal 6 damage", "Deal 3 damage to a character"
    if 'deal' in card_text_lower and 'damage' in card_text_lower:
        # Check if it's specifically to all (no target needed)
        if 'to all' in card_text_lower or 'to each' in card_text_lower:
            logger.debug("Detected AoE damage spell - no target needed")
            return 'no_target'

        # Check if it can only hit minions
        if 'minion' in card_text_lower and 'character' not in card_text_lower:
            if 'enemy' in card_text_lower:
                logger.debug("Detected damage spell targeting enemy minion")
                return 'enemy_minion'
            elif 'friendly' in card_text_lower:
                logger.debug("Detected damage spell targeting friendly minion")
                return 'friendly_minion'
            else:
                logger.debug("Detected damage spell targeting any minion")
                return 'any_minion'

        # Default for damage spells: target enemy hero (most aggressive play)
        # This handles cards like "Deal 6 damage" which can hit face or minions
        logger.debug("Detected direct damage spell - defaulting to enemy hero")
        return 'enemy_hero'

    # Buff/buff spells for minions
    if ('give' in card_text_lower or 'grant' in card_text_lower) and 'minion' in card_text_lower:
        if 'friendly' in card_text_lower or 'your' in card_text_lower:
            logger.debug("Detected friendly buff spell")
            return 'friendly_minion'
        elif 'enemy' in card_text_lower:
            logger.debug("Detected enemy debuff spell")
            return 'enemy_minion'
        else:
            logger.debug("Detected minion buff/debuff spell")
            return 'any_minion'

    # Destruction spells
    if 'destroy' in card_text_lower:
        if 'enemy' in card_text_lower:
            logger.debug("Detected destroy enemy spell")
            return 'enemy_minion'
        elif 'friendly' not in card_text_lower and 'minion' in card_text_lower:
            logger.debug("Detected destroy any minion spell")
            return 'any_minion'

    # Silence effects
    if 'silence' in card_text_lower and 'minion' in card_text_lower:
        logger.debug("Detected silence spell")
        return 'any_minion'

    # Freeze effects
    if 'freeze' in card_text_lower:
        if 'enemy' in card_text_lower:
            logger.debug("Detected freeze enemy spell")
            return 'enemy_hero'
        elif 'minion' in card_text_lower:
            logger.debug("Detected freeze minion spell")
            return 'any_minion'

    # Transform effects (like Polymorph, Hex)
    if 'transform' in card_text_lower or 'polymorph' in card_text_lower or 'hex' in card_text_lower:
        logger.debug("Detected transform spell - targeting enemy minion")
        return 'enemy_minion'

    # Return effects (return to hand)
    if 'return' in card_text_lower and 'hand' in card_text_lower:
        if 'enemy' in card_text_lower:
            logger.debug("Detected return enemy spell")
            return 'enemy_minion'
        else:
            logger.debug("Detected return minion spell")
            return 'any_minion'

    # Default: for unknown spells, assume no target
    # (but most common spells should be caught above)
    logger.debug("Unknown spell type - defaulting to no target")
    return 'no_target'


@register_skill("hover_over_card")
def hover_over_card(card_index, num_cards_in_hand):
    """
    Hovers the mouse over a card in the player's hand to reveal its details.
    This enlarges the card so detailed information can be captured.

    Parameters:
    - card_index: The index of the card to hover over (0-based)
    - num_cards_in_hand: The total number of cards currently in hand

    Returns:
    - True if successful, False otherwise
    """
    logger.write(f"Hovering over card at index {card_index} from {num_cards_in_hand} cards in hand")

    if num_cards_in_hand < 1 or num_cards_in_hand > 10:
        logger.warn(f"Invalid number of cards in hand: {num_cards_in_hand}")
        return False

    if card_index < 0 or card_index >= num_cards_in_hand:
        logger.warn(f"Invalid card index {card_index} for {num_cards_in_hand} cards in hand")
        return False

    # Get card position based on the number of cards in hand
    if num_cards_in_hand not in CARD_POSITIONS:
        logger.warn(f"No position data for {num_cards_in_hand} cards")
        return False

    card_positions = CARD_POSITIONS[num_cards_in_hand]
    target_card = None

    for card in card_positions:
        if card["index"] == card_index:
            target_card = card
            break

    if not target_card:
        logger.warn(f"Could not find card with index {card_index}")
        return False

    # Move mouse to the card and hover
    x, y = target_card["position"]
    logger.debug(f"Moving to card at ({x}, {y}) and hovering")
    io_env.mouse_move(x, y)
    time.sleep(0.8)  # Wait for the card to enlarge

    logger.write(f"Successfully hovered over card at index {card_index}")
    return True


@register_skill("play_card")
def play_card(card_index, num_cards_in_hand, target_type='board', target_position=None):
    """
    Plays a card from the player's hand to the board or to a target.

    Parameters:
    - card_index: The index of the card to play (0-based)
    - num_cards_in_hand: The total number of cards currently in hand
    - target_type: Type of target ('board', 'no_target', 'enemy_minion', 'friendly_minion', 'enemy_hero')
    - target_position: Tuple (x, y) for where to drag the card, or None to use default
    """
    logger.write(f"Playing card at index {card_index} (target_type: {target_type})")

    if num_cards_in_hand < 1 or num_cards_in_hand > 10:
        logger.warn(f"Invalid number of cards in hand: {num_cards_in_hand}")
        return False

    if card_index < 0 or card_index >= num_cards_in_hand:
        logger.warn(f"Invalid card index {card_index} for {num_cards_in_hand} cards in hand")
        return False

    # Get card position based on the number of cards in hand
    if num_cards_in_hand not in CARD_POSITIONS:
        logger.warn(f"No position data for {num_cards_in_hand} cards")
        return False

    card_positions = CARD_POSITIONS[num_cards_in_hand]
    target_card = None

    for card in card_positions:
        if card["index"] == card_index:
            target_card = card
            break

    if not target_card:
        logger.warn(f"Could not find card with index {card_index}")
        return False

    # Move mouse to the card
    x, y = target_card["position"]
    logger.debug(f"Moving to card at ({x}, {y})")
    io_env.mouse_move(x, y)
    time.sleep(0.5)

    # Hold left mouse button
    io_env.mouse_hold('left')
    time.sleep(0.5)

    # Determine where to drag the card based on target type
    if target_position:
        # Use provided target position
        drag_x, drag_y = target_position
        logger.debug(f"Dragging to specified position ({drag_x}, {drag_y})")
    elif target_type == 'board' or target_type == 'no_target':
        # Minions and no-target spells go to the board
        drag_x, drag_y = BOARD_POSITION
        logger.debug(f"Dragging to board position ({drag_x}, {drag_y})")
    elif target_type == 'enemy_hero':
        # Target enemy hero
        drag_x, drag_y = OPPONENT_HERO_POSITION
        logger.debug(f"Dragging to enemy hero ({drag_x}, {drag_y})")
    elif target_type == 'enemy_minion':
        # Default to first enemy minion position (center of enemy board)
        drag_x, drag_y = 960, 400  # Center of enemy board area
        logger.debug(f"Dragging to enemy minion area ({drag_x}, {drag_y})")
    elif target_type == 'friendly_minion':
        # Default to center of friendly board
        drag_x, drag_y = 960, 581
        logger.debug(f"Dragging to friendly minion area ({drag_x}, {drag_y})")
    elif target_type == 'any_minion':
        # Target enemy minion by default (more aggressive)
        drag_x, drag_y = 960, 400
        logger.debug(f"Dragging to any minion (defaulting to enemy) ({drag_x}, {drag_y})")
    else:
        # Fallback to board position
        drag_x, drag_y = BOARD_POSITION
        logger.warn(f"Unknown target type '{target_type}', using board position")

    # Drag to target position
    io_env.mouse_move(drag_x, drag_y)
    time.sleep(0.5)

    # Release left mouse button to play the card
    io_env.mouse_release('left')
    time.sleep(0.5)
    io_env.mouse_move(PLAYER_HERO_POSITION[0], PLAYER_HERO_POSITION[1])  # Move back to neutral position
    time.sleep(1)  # Wait for animations

    logger.write(f"Successfully played card at index {card_index} with target type '{target_type}'")
    return True


@register_skill("attack_opponent")
def attack_opponent(minion_index, num_minions_on_board):
    """
    Commands a minion on the player's board to attack the opponent's hero.
    
    Parameters:
    - minion_index: The index of the minion on the board (0-based, from left to right)
    - num_minions_on_board: The total number of minions on the player's board
    """
    logger.write(f"Attacking with minion at index {minion_index} from {num_minions_on_board} minions on board")
    
    if num_minions_on_board < 1 or num_minions_on_board > 7:
        logger.warn(f"Invalid number of minions on board: {num_minions_on_board}")
        return False
    
    if minion_index < 0 or minion_index >= num_minions_on_board:
        logger.warn(f"Invalid minion index {minion_index} for {num_minions_on_board} minions on board")
        return False
    
    # Get minion position based on the number of minions on board
    if num_minions_on_board not in PLAYER_BOARD_POSITIONS:
        logger.warn(f"No position data for {num_minions_on_board} minions")
        return False
        
    minion_positions = PLAYER_BOARD_POSITIONS[num_minions_on_board]
    target_minion = None
    
    for minion in minion_positions:
        if minion["index"] == minion_index:
            target_minion = minion
            break
    
    if not target_minion:
        logger.warn(f"Could not find minion with index {minion_index}")
        return False
    
    # Move mouse to the minion
    x, y = target_minion["position"]
    logger.debug(f"Moving to minion at ({x}, {y})")
    io_env.mouse_move(x, y)
    time.sleep(0.5)
    
    # Hold left mouse button
    io_env.mouse_hold('left')
    time.sleep(0.5)
    
    # Drag to opponent hero position
    logger.debug(f"Dragging to opponent hero at ({OPPONENT_HERO_POSITION[0]}, {OPPONENT_HERO_POSITION[1]})")
    io_env.mouse_move(OPPONENT_HERO_POSITION[0], OPPONENT_HERO_POSITION[1])
    time.sleep(0.5)
    
    # Release left mouse button to attack
    io_env.mouse_release('left')
    time.sleep(1)  # Wait for animations
    
    logger.write(f"Successfully attacked with minion at index {minion_index}")
    return True


@register_skill("attack_enemy_minion")
def attack_enemy_minion(attacker_index, target_index, num_friendly, num_enemy):
    """
    Commands a friendly minion to attack an enemy minion (trading).

    Parameters:
    - attacker_index: The index of the attacking minion on player's board (0-based, from left to right)
    - target_index: The index of the target enemy minion (0-based, from left to right)
    - num_friendly: Total number of friendly minions on the player's board
    - num_enemy: Total number of enemy minions on the opponent's board
    """
    logger.write(f"Trading: Minion {attacker_index} attacking enemy minion {target_index}")
    logger.write(f"Friendly minions: {num_friendly}, Enemy minions: {num_enemy}")

    # Validate friendly minion parameters
    if num_friendly < 1 or num_friendly > 7:
        logger.warn(f"Invalid number of friendly minions: {num_friendly}")
        return False

    if attacker_index < 0 or attacker_index >= num_friendly:
        logger.warn(f"Invalid attacker index {attacker_index} for {num_friendly} friendly minions")
        return False

    # Validate enemy minion parameters
    if num_enemy < 1 or num_enemy > 7:
        logger.warn(f"Invalid number of enemy minions: {num_enemy}")
        return False

    if target_index < 0 or target_index >= num_enemy:
        logger.warn(f"Invalid target index {target_index} for {num_enemy} enemy minions")
        return False

    # Get attacker position from player board
    if num_friendly not in PLAYER_BOARD_POSITIONS:
        logger.warn(f"No position data for {num_friendly} friendly minions")
        return False

    friendly_positions = PLAYER_BOARD_POSITIONS[num_friendly]
    attacker_minion = None

    for minion in friendly_positions:
        if minion["index"] == attacker_index:
            attacker_minion = minion
            break

    if not attacker_minion:
        logger.warn(f"Could not find attacker minion with index {attacker_index}")
        return False

    # Get target position from opponent board
    if num_enemy not in OPPONENT_BOARD_POSITIONS:
        logger.warn(f"No position data for {num_enemy} enemy minions")
        return False

    enemy_positions = OPPONENT_BOARD_POSITIONS[num_enemy]
    target_minion = None

    for minion in enemy_positions:
        if minion["index"] == target_index:
            target_minion = minion
            break

    if not target_minion:
        logger.warn(f"Could not find target minion with index {target_index}")
        return False

    # Move mouse to the attacker minion
    attacker_x, attacker_y = attacker_minion["position"]
    logger.debug(f"Moving to attacker minion at ({attacker_x}, {attacker_y})")
    io_env.mouse_move(attacker_x, attacker_y)
    time.sleep(0.5)

    # Hold left mouse button
    io_env.mouse_hold('left')
    time.sleep(0.5)

    # Drag to target enemy minion
    target_x, target_y = target_minion["position"]
    logger.debug(f"Dragging to enemy minion at ({target_x}, {target_y})")
    io_env.mouse_move(target_x, target_y)
    time.sleep(0.5)

    # Release left mouse button to attack
    io_env.mouse_release('left')
    time.sleep(1.2)  # Wait for attack animation

    logger.write(f"✓ Successfully traded minion {attacker_index} into enemy minion {target_index}")
    return True


@register_skill("end_turn")
def end_turn():
    """
    Clicks the end turn button to pass the turn to the opponent.
    """
    logger.write("Ending turn...")
    
    # Move mouse to end turn button position
    logger.debug(f"Moving to end turn button at ({END_TURN_BUTTON_POSITION[0]}, {END_TURN_BUTTON_POSITION[1]})")
    io_env.mouse_move(END_TURN_BUTTON_POSITION[0], END_TURN_BUTTON_POSITION[1])
    time.sleep(0.5)
    
    # Click the end turn button
    io_env.mouse_click_button('left')
    time.sleep(1)  # Wait for animations
    
    logger.write("Turn ended successfully")
    return True


@register_skill("use_hero_power")
def use_hero_power():
    """
    Clicks the hero power button to use the hero's special ability.
    """
    logger.write("Using hero power...")
    
    # Move mouse to hero power button position
    logger.debug(f"Moving to hero power button at ({HERO_POWER_POSITION[0]}, {HERO_POWER_POSITION[1]})")
    io_env.mouse_move(HERO_POWER_POSITION[0], HERO_POWER_POSITION[1])
    time.sleep(0.5)
    
    # Click the hero power button
    io_env.mouse_click_button('left')
    time.sleep(1)  # Wait for animations
    
    logger.write("Hero power used successfully")
    return True


@register_skill("hero_attack_face")
def hero_attack_face():
    """
    Commands the player's hero to attack the opponent's face (hero).
    Only works when the hero has a weapon equipped (green glowing border on hero portrait).

    Returns:
    - True if successful, False otherwise
    """
    logger.write("Hero attacking opponent's face...")

    # Move mouse to player hero position
    logger.debug(f"Moving to player hero at ({PLAYER_HERO_POSITION[0]}, {PLAYER_HERO_POSITION[1]})")
    io_env.mouse_move(PLAYER_HERO_POSITION[0], PLAYER_HERO_POSITION[1])
    time.sleep(0.5)

    # Hold left mouse button
    io_env.mouse_hold('left')
    time.sleep(0.5)

    # Drag to opponent hero position
    logger.debug(f"Dragging to opponent hero at ({OPPONENT_HERO_POSITION[0]}, {OPPONENT_HERO_POSITION[1]})")
    io_env.mouse_move(OPPONENT_HERO_POSITION[0], OPPONENT_HERO_POSITION[1])
    time.sleep(0.5)

    # Release left mouse button to attack
    io_env.mouse_release('left')
    time.sleep(1)  # Wait for attack animation

    logger.write("✓ Hero successfully attacked opponent's face")
    return True


@register_skill("hero_attack_minion")
def hero_attack_minion(target_index, num_enemy_minions):
    """
    Commands the player's hero to attack an enemy minion.
    Only works when the hero has a weapon equipped (green glowing border on hero portrait).

    Parameters:
    - target_index: The index of the enemy minion to attack (0-based, from left to right)
    - num_enemy_minions: Total number of enemy minions on the board

    Returns:
    - True if successful, False otherwise
    """
    logger.write(f"Hero attacking enemy minion at index {target_index}")

    # Validate parameters
    if num_enemy_minions < 1 or num_enemy_minions > 7:
        logger.warn(f"Invalid number of enemy minions: {num_enemy_minions}")
        return False

    if target_index < 0 or target_index >= num_enemy_minions:
        logger.warn(f"Invalid target index {target_index} for {num_enemy_minions} enemy minions")
        return False

    # Get target position from opponent board
    if num_enemy_minions not in OPPONENT_BOARD_POSITIONS:
        logger.warn(f"No position data for {num_enemy_minions} enemy minions")
        return False

    enemy_positions = OPPONENT_BOARD_POSITIONS[num_enemy_minions]
    target_minion = None

    for minion in enemy_positions:
        if minion["index"] == target_index:
            target_minion = minion
            break

    if not target_minion:
        logger.warn(f"Could not find target minion with index {target_index}")
        return False

    # Move mouse to player hero position
    logger.debug(f"Moving to player hero at ({PLAYER_HERO_POSITION[0]}, {PLAYER_HERO_POSITION[1]})")
    io_env.mouse_move(PLAYER_HERO_POSITION[0], PLAYER_HERO_POSITION[1])
    time.sleep(0.5)

    # Hold left mouse button
    io_env.mouse_hold('left')
    time.sleep(0.5)

    # Drag to target enemy minion
    target_x, target_y = target_minion["position"]
    logger.debug(f"Dragging to enemy minion at ({target_x}, {target_y})")
    io_env.mouse_move(target_x, target_y)
    time.sleep(0.5)

    # Release left mouse button to attack
    io_env.mouse_release('left')
    time.sleep(1.2)  # Wait for attack animation

    logger.write(f"✓ Hero successfully attacked enemy minion at index {target_index}")
    return True


@register_skill("target_minion")
def target_minion(minion_index, is_enemy=True):
    """
    Helper function to target a specific minion.

    Parameters:
    - minion_index: Index of the minion to target
    - is_enemy: True if targeting enemy minion, False if targeting friendly minion
    """
    logger.write(f"Targeting {'enemy' if is_enemy else 'friendly'} minion at index {minion_index}")
    
    # This is a simplified version - you'd need actual board state to determine positions
    if is_enemy:
        # Enemy minions are in the upper part of the board
        y_position = 400
    else:
        # Friendly minions are in the lower part
        y_position = 581
    
    # Calculate x position based on index (simplified)
    x_position = 700 + (minion_index * 140)
    
    logger.debug(f"Targeting minion at approximately ({x_position}, {y_position})")
    return (x_position, y_position)


@register_skill("target_hero")
def target_hero(is_enemy=True):
    """
    Helper function to target a hero.
    
    Parameters:
    - is_enemy: True if targeting enemy hero, False if targeting own hero
    """
    if is_enemy:
        logger.write("Targeting enemy hero")
        return OPPONENT_HERO_POSITION
    else:
        logger.write("Targeting own hero")
        return PLAYER_HERO_POSITION


@register_skill("play_card_with_details")
def play_card_with_details(card_index, num_cards_in_hand, card_type='Minion', card_text=''):
    """
    Plays a card with automatic target detection based on card type and text.

    Parameters:
    - card_index: The index of the card to play (0-based)
    - num_cards_in_hand: The total number of cards currently in hand
    - card_type: The type of card (Minion, Spell, Weapon, etc.)
    - card_text: The card's effect text

    Returns:
    - True if successful, False otherwise
    """
    logger.write(f"Playing card with details: type={card_type}, text='{card_text[:50]}...'")

    # Determine the target type based on card details
    target_type = determine_spell_target_type(card_text, card_type)

    logger.info(f"Determined target type: {target_type}")

    # Play the card with the appropriate target
    return play_card(card_index, num_cards_in_hand, target_type=target_type)


# Export all skills
__all__ = [
    "view_game_state",
    "hover_over_card",
    "play_card",
    "play_card_with_details",
    "determine_spell_target_type",
    "attack_opponent",
    "attack_enemy_minion",
    "hero_attack_face",
    "hero_attack_minion",
    "end_turn",
    "use_hero_power",
    "target_minion",
    "target_hero",
]