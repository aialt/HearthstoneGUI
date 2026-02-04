import time
from typing import Dict, Tuple
from PIL import Image
import numpy as np

from agent.config import Config
from agent.log import Logger
from agent.provider.base import BaseProvider

config = Config()
logger = Logger()


class TurnDetector(BaseProvider):
    """Detects whose turn it is by analyzing the end turn button"""
    
    # End turn button location (adjust based on the resolution)
    END_TURN_BUTTON_REGION = (1558, 470, 1570, 480)  # (x1, y1, x2, y2)
    
    # Color thresholds for detection
    GREEN_THRESHOLD = {'r': (0, 100), 'g': (100, 255), 'b': (0, 100)}
    YELLOW_THRESHOLD = {'r': (120, 255), 'g': (110, 230), 'b': (0, 20)}
    GRAY_THRESHOLD = {'r': (50, 100), 'g': (50, 100), 'b': (50, 150)}
    
    def __init__(self, ui_control):
        super().__init__()
        self.ui_control = ui_control
        self.last_state = None
    
    def get_button_state(self, screenshot_path: str = None) -> str:
        """
        Analyze the end turn button to determine game state
        Returns: 'enemy_turn', 'player_turn', 'player_ready_to_end', or 'unknown'
        """
        if not screenshot_path:
            # Take a quick screenshot
            tid = time.time()
            screenshot_path = self.ui_control.take_screenshot(tid)
        
        img = Image.open(screenshot_path)
        button_img = img.crop(self.END_TURN_BUTTON_REGION)
        
        # Convert to numpy array for color analysis
        pixels = np.array(button_img)
        
        # Calculate average color
        avg_color = np.mean(pixels, axis=(0, 1))
        r, g, b = avg_color[:3]
        
        # Determine button state based on color
        if self._is_green(r, g, b):
            return 'player_ready_to_end'  # Green - player should end turn
        elif self._is_yellow(r, g, b):
            return 'player_turn'  # Yellow - player's turn, can take actions
        elif self._is_gray(r, g, b):
            return 'enemy_turn'  # Gray - enemy's turn
        else:
            logger.warn(f"Unknown button color: R={r:.0f}, G={g:.0f}, B={b:.0f}")
            return 'unknown'
    
    def _is_green(self, r, g, b) -> bool:
        return (self.GREEN_THRESHOLD['r'][0] <= r <= self.GREEN_THRESHOLD['r'][1] and
                self.GREEN_THRESHOLD['g'][0] <= g <= self.GREEN_THRESHOLD['g'][1] and
                self.GREEN_THRESHOLD['b'][0] <= b <= self.GREEN_THRESHOLD['b'][1])
    
    def _is_yellow(self, r, g, b) -> bool:
        return (self.YELLOW_THRESHOLD['r'][0] <= r <= self.YELLOW_THRESHOLD['r'][1] and
                self.YELLOW_THRESHOLD['g'][0] <= g <= self.YELLOW_THRESHOLD['g'][1] and
                self.YELLOW_THRESHOLD['b'][0] <= b <= self.YELLOW_THRESHOLD['b'][1])
    
    def _is_gray(self, r, g, b) -> bool:
        return (self.GRAY_THRESHOLD['r'][0] <= r <= self.GRAY_THRESHOLD['r'][1] and
                self.GRAY_THRESHOLD['g'][0] <= g <= self.GRAY_THRESHOLD['g'][1] and
                self.GRAY_THRESHOLD['b'][0] <= b <= self.GRAY_THRESHOLD['b'][1])
    
    def wait_for_player_turn(self, check_interval: float = 1.0, max_wait: float = 120.0):
        """
        Wait until it's the player's turn
        Returns when button is yellow or green (player can act)
        """
        logger.write("Waiting for player's turn...")
        start_time = time.time()
        
        while time.time() - start_time < max_wait:
            state = self.get_button_state()
            
            if state != self.last_state:
                logger.write(f"Turn state changed: {self.last_state} -> {state}")
                self.last_state = state
            
            if state in ['player_turn', 'player_ready_to_end']:
                logger.write(f"Player's turn detected! State: {state}")
                # Wait for animations to complete before analyzing the board
                time.sleep(2)
                return state
            elif state == 'enemy_turn':
                logger.debug("Enemy turn in progress, waiting...")
            else:
                logger.warn(f"Unknown state: {state}, continuing to wait...")
            
            time.sleep(check_interval)
        
        logger.error(f"Timeout waiting for player turn after {max_wait} seconds")
        return 'timeout'