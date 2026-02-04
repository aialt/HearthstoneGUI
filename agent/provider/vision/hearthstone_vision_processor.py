
import os
import time
import json
from typing import Dict, List, Tuple, Any
from PIL import Image, ImageDraw, ImageFont
import numpy as np

from agent.config import Config
from agent.log import Logger
from agent.provider.base import BaseProvider

config = Config()
logger = Logger()


class HearthstoneVisionProcessor(BaseProvider):
    """
    Processes Hearthstone screenshots by cropping them into three regions:
    1. Board area (player and opponent minions, end turn button)
    2. Opponent area (health, armor, hero power)
    3. Player area (health, armor, mana, hand)
    """
    
    # Define the regions to crop (x1, y1, x2, y2)
    REGIONS = {
        "board": {
            "coords": (427, 309, 1651, 718),
            "description": "Game Board - Minions and End Turn Button"
        },
        "opponent": {
            "coords": (730, 22, 1270, 300),
            "description": "Opponent - Health and Hero Info"
        },
        "player": {
            "coords": (580, 700, 1314, 1072),
            "description": "Player - Health, Mana and Hand"
        }
    }
    
    def __init__(self):
        super(HearthstoneVisionProcessor, self).__init__()
        self.font = None
        self._init_font()
        self.analysis_dir = None
        self._setup_analysis_directory()
        logger.info("HearthstoneVisionProcessor initialized")
        logger.info("Crop regions defined:")
        for region_name, region_info in self.REGIONS.items():
            coords = region_info["coords"]
            logger.info(f"  - {region_name}: {coords} - {region_info['description']}")
    
    def _setup_analysis_directory(self):
        """Create a directory for saving analysis data"""
        self.analysis_dir = os.path.join(config.work_dir, 'hearthstone_analysis')
        os.makedirs(self.analysis_dir, exist_ok=True)
        
        # Create subdirectories for organization
        self.crops_dir = os.path.join(self.analysis_dir, 'cropped_regions')
        self.analysis_results_dir = os.path.join(self.analysis_dir, 'analysis_results')
        os.makedirs(self.crops_dir, exist_ok=True)
        os.makedirs(self.analysis_results_dir, exist_ok=True)
        
        logger.info(f"Analysis directories created:")
        logger.info(f"  - Crops: {self.crops_dir}")
        logger.info(f"  - Results: {self.analysis_results_dir}")
    
    def _init_font(self):
        """Initialize font for labeling cropped images"""
        try:
            self.font = ImageFont.truetype("arial.ttf", 24)
        except:
            try:
                self.font = ImageFont.truetype("Arial.ttf", 24)
            except:
                # Fallback to default font
                self.font = ImageFont.load_default()
                logger.warn("Using default font for image labels")
    
    def crop_screenshot(self, screenshot_path: str) -> Dict[str, str]:
        """
        Crop a screenshot into three regions and save them as separate images.
        
        Args:
            screenshot_path: Path to the full screenshot
            
        Returns:
            Dictionary mapping region names to cropped image paths
        """
        logger.info(f"Starting to crop screenshot: {screenshot_path}")
        
        try:
            # Load the original screenshot
            original = Image.open(screenshot_path)
            logger.info(f"Original image size: {original.size}")
            
            # Create timestamp for this analysis session
            timestamp = str(int(time.time() * 1000))  # Millisecond precision
            session_dir = os.path.join(self.crops_dir, f"session_{timestamp}")
            os.makedirs(session_dir, exist_ok=True)
            
            cropped_paths = {}
            
            for region_name, region_info in self.REGIONS.items():
                logger.debug(f"Cropping {region_name} region...")
                
                # Crop the region
                coords = region_info["coords"]
                cropped = original.crop(coords)
                cropped_size = cropped.size
                logger.debug(f"  - Cropped size: {cropped_size}")
                
                # Add label to the cropped image
                labeled = self._add_label(cropped, region_info["description"])
                
                # Save in the session directory
                crop_filename = f"{region_name}_{timestamp}.jpg"
                crop_path = os.path.join(session_dir, crop_filename)
                labeled.save(crop_path, quality=95)
                
                cropped_paths[region_name] = crop_path
                logger.info(f"✓ Saved {region_name} crop: {crop_path}")
            
            # Save the original screenshot in the session directory too
            original_copy_path = os.path.join(session_dir, f"original_{timestamp}.jpg")
            original.save(original_copy_path, quality=95)
            cropped_paths["original"] = original_copy_path
            
            # Save metadata about this cropping session
            metadata = {
                "timestamp": timestamp,
                "original_screenshot": screenshot_path,
                "original_copy": original_copy_path,
                "regions": self.REGIONS,
                "cropped_files": cropped_paths
            }
            
            metadata_path = os.path.join(session_dir, "metadata.json")
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            logger.info(f"Successfully cropped screenshot into {len(self.REGIONS)} regions")
            logger.info(f"Session data saved in: {session_dir}")
            
            # Store session info for later use
            cropped_paths["session_dir"] = session_dir
            cropped_paths["timestamp"] = timestamp
            
            return cropped_paths
            
        except Exception as e:
            logger.error(f"Error cropping screenshot: {e}")
            raise
    
    def _add_label(self, image: Image.Image, label: str) -> Image.Image:
        """
        Add a text label to the top-left corner of an image.
        
        Args:
            image: PIL Image to label
            label: Text to add to the image
            
        Returns:
            Labeled PIL Image
        """
        # Create a new image with extra space for the label
        label_height = 30
        new_height = image.height + label_height
        
        # Create new image with white background for label area
        labeled_image = Image.new('RGB', (image.width, new_height), 'white')
        
        # Paste original image below label area
        labeled_image.paste(image, (0, label_height))
        
        # Draw the label
        draw = ImageDraw.Draw(labeled_image)
        draw.rectangle([(0, 0), (image.width, label_height)], fill='black')
        draw.text((5, 5), label, fill='white', font=self.font)
        
        return labeled_image
    
    def process_screenshot_for_analysis(self, screenshot_path: str) -> Dict[str, Any]:
        """
        Process a screenshot and prepare it for GPT-4V analysis.
        
        Args:
            screenshot_path: Path to the full screenshot
            
        Returns:
            Dictionary containing paths to cropped images and metadata
        """
        logger.info("=" * 40)
        logger.info("PROCESSING SCREENSHOT FOR ANALYSIS")
        logger.info("=" * 40)
        
        # Check if the screenshot file exists and is recent
        if os.path.exists(screenshot_path):
            file_mod_time = os.path.getmtime(screenshot_path)
            current_time = time.time()
            age_seconds = current_time - file_mod_time
            logger.info(f"Screenshot age: {age_seconds:.2f} seconds")
        else:
            logger.error(f"Screenshot does not exist: {screenshot_path}")
            raise FileNotFoundError(f"Screenshot not found: {screenshot_path}")
        
        cropped_paths = self.crop_screenshot(screenshot_path)
        
        result = {
            "full_screenshot": screenshot_path,
            "cropped_images": cropped_paths,
            "regions": self.REGIONS,
            "session_dir": cropped_paths.get("session_dir"),
            "timestamp": cropped_paths.get("timestamp")
        }
        
        logger.info("Processing complete!")
        logger.info("=" * 40)
        
        return result