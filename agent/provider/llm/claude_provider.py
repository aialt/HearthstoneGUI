"""
Claude Provider using the official Anthropic API.

This provider uses the standard Anthropic API with a simple API key,
replacing the more complex AWS Bedrock integration.
"""

import os
import base64
import re
import json
import asyncio
from typing import Any, Dict, List, Tuple, Union, Literal, Set, Sequence, Optional

import backoff

from agent import constants
from agent.provider.base import LLMProvider
from agent.config import Config
from agent.log import Logger
from agent.utils.json_utils import load_json
from agent.utils.file_utils import assemble_project_path
from agent.utils.encoding_utils import encode_data_to_base64_path

config = Config()
logger = Logger()

# Try to import anthropic, provide helpful error if not installed
try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False
    logger.warn("anthropic package not installed. Install with: pip install anthropic")

MAX_TOKENS = {
    "claude-3-opus-20240229": 4096,
    "claude-3-sonnet-20240229": 4096,
    "claude-3-haiku-20240307": 4096,
    "claude-3-5-sonnet-20241022": 8192,
    "claude-3-5-haiku-20241022": 8192,
    # Claude 4.5 models (2025)
    "claude-4-5-opus-20251101": 16384,
    "claude-4-5-sonnet-20251101": 16384,
}

PROVIDER_SETTING_API_KEY = "api_key_var"
PROVIDER_SETTING_COMP_MODEL = "comp_model"
PROVIDER_SETTING_THINKING_BUDGET = "thinking_budget_tokens"  # Optional thinking budget


class ClaudeProvider(LLMProvider):
    """
    Claude provider using the official Anthropic API.

    Much simpler than the AWS Bedrock approach - just needs an API key.
    """

    client: Any = None
    llm_model: str = ""

    allowed_special: Union[Literal["all"], Set[str]] = set()
    disallowed_special: Union[Literal["all"], Set[str], Sequence[str]] = "all"
    request_timeout: Optional[Union[float, Tuple[float, float]]] = None

    def __init__(self) -> None:
        """Initialize the Claude provider."""
        self.retries = 5

    def init_provider(self, provider_cfg) -> None:
        """Initialize the provider with configuration."""
        if not ANTHROPIC_AVAILABLE:
            raise ImportError(
                "anthropic package is required for ClaudeProvider. "
                "Install with: pip install anthropic"
            )
        self.provider_cfg = self._parse_config(provider_cfg)

    def _parse_config(self, provider_cfg) -> dict:
        """Parse the configuration and initialize the client."""
        conf_dict = dict()

        if isinstance(provider_cfg, dict):
            conf_dict = provider_cfg
        else:
            path = assemble_project_path(provider_cfg)
            conf_dict = load_json(path)

        # Get API key from environment variable
        api_key_var = conf_dict.get(PROVIDER_SETTING_API_KEY, "ANTHROPIC_API_KEY")
        api_key = os.getenv(api_key_var)

        if not api_key:
            raise ValueError(
                f"Anthropic API key not found. Set the {api_key_var} environment variable."
            )

        self.llm_model = conf_dict[PROVIDER_SETTING_COMP_MODEL]

        # Optional thinking budget for Claude 4.5 hybrid reasoning
        self.thinking_budget = conf_dict.get(PROVIDER_SETTING_THINKING_BUDGET, 1024)
        if self.thinking_budget is None:
            self.thinking_budget = 1024

        # Initialize the Anthropic client
        self.client = anthropic.Anthropic(api_key=api_key)

        logger.info(f"ClaudeProvider initialized with model: {self.llm_model}")

        return conf_dict

    def _is_thinking_model(self, model: str) -> bool:
        """Check if the model supports hybrid reasoning (thinking)."""
        thinking_models = ['claude-4-5', 'claude-4.5', 'claude-opus-4', 'claude-sonnet-4']
        return any(prefix in model.lower() for prefix in thinking_models)

    def create_completion(
        self,
        messages: List[Dict[str, str]],
        model: str | None = None,
        temperature: float = config.temperature,
        seed: int = config.seed,
        max_tokens: int = config.max_tokens,
    ) -> Tuple[str, Dict[str, int]]:
        """
        Create a chat completion using the Anthropic API.

        Supports both text and vision (images).
        """
        if model is None:
            model = self.llm_model

        logger.info(f"# ClaudeProvider # Requesting {model} completion...")

        @backoff.on_exception(
            backoff.constant,
            (Exception),
            max_tries=self.retries,
            interval=10,
        )
        def _generate_response_with_retry(
            messages: List[Dict[str, str]],
            model: str,
            temperature: float,
            max_tokens: int = 1024,
        ) -> Tuple[str, Dict[str, int]]:
            # Extract system message
            system_content = None
            filtered_messages = []

            for message in messages:
                if message["role"] == "system":
                    # Extract system content
                    if isinstance(message["content"], list):
                        system_content = message["content"][0].get("text", "")
                    else:
                        system_content = message["content"]
                else:
                    filtered_messages.append(message)

            # Convert messages to Anthropic format
            anthropic_messages = self._convert_messages_to_anthropic_format(filtered_messages)

            # Check if this model supports thinking (Claude 4.5+)
            use_thinking = self._is_thinking_model(model)

            # Make the API call
            if use_thinking:
                # Claude 4.5+ with hybrid reasoning
                # Ensure max_tokens > thinking_budget (required by API)
                effective_max_tokens = max(max_tokens, self.thinking_budget + 1024)
                logger.info(f"Using Claude thinking mode with budget: {self.thinking_budget}, max_tokens: {effective_max_tokens}")
                response = self.client.messages.create(
                    model=model,
                    max_tokens=effective_max_tokens,
                    thinking={
                        "type": "enabled",
                        "budget_tokens": self.thinking_budget
                    },
                    system=system_content if system_content else "",
                    messages=anthropic_messages,
                )
            else:
                # Standard Claude models
                response = self.client.messages.create(
                    model=model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    system=system_content if system_content else "",
                    messages=anthropic_messages,
                )

            if response is None:
                logger.error("Failed to get a response from Claude.")
                raise Exception("No response from Claude API")

            # Extract the response text - Claude 4.5 returns 'thought' and 'text' blocks
            message_text = ""
            for block in response.content:
                if hasattr(block, 'type') and block.type == "text":
                    message_text = block.text
                    break
                elif hasattr(block, 'text'):
                    message_text = block.text
                    break

            # Extract usage info - ensure all values are integers, not None
            input_tokens = getattr(response.usage, 'input_tokens', None) or 0
            output_tokens = getattr(response.usage, 'output_tokens', None) or 0
            info = {
                "prompt_tokens": input_tokens,
                "completion_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            }

            logger.info(f"# ClaudeProvider # Response received from {model}.")

            return message_text, info

        return _generate_response_with_retry(
            messages,
            model,
            temperature,
            max_tokens,
        )

    async def create_completion_async(
        self,
        messages: List[Dict[str, str]],
        model: str | None = None,
        temperature: float = config.temperature,
        seed: int = config.seed,
        max_tokens: int = config.max_tokens,
    ) -> Tuple[str, Dict[str, int]]:
        """
        Async version of create_completion using the Anthropic API.
        """
        if model is None:
            model = self.llm_model

        logger.info(f"# ClaudeProvider # Requesting {model} completion (async)...")

        @backoff.on_exception(
            backoff.constant,
            (Exception),
            max_tries=self.retries,
            interval=10,
        )
        async def _generate_response_with_retry_async(
            messages: List[Dict[str, str]],
            model: str,
            temperature: float,
            max_tokens: int = 1024,
        ) -> Tuple[str, Dict[str, int]]:
            # Extract system message
            system_content = None
            filtered_messages = []

            for message in messages:
                if message["role"] == "system":
                    if isinstance(message["content"], list):
                        system_content = message["content"][0].get("text", "")
                    else:
                        system_content = message["content"]
                else:
                    filtered_messages.append(message)

            # Convert messages to Anthropic format
            anthropic_messages = self._convert_messages_to_anthropic_format(filtered_messages)

            # Check if this model supports thinking (Claude 4.5+)
            use_thinking = self._is_thinking_model(model)

            # Make the API call via thread (anthropic client is sync)
            if use_thinking:
                # Ensure max_tokens > thinking_budget (required by API)
                effective_max_tokens = max(max_tokens, self.thinking_budget + 1024)
                logger.info(f"Using Claude thinking mode with budget: {self.thinking_budget}, max_tokens: {effective_max_tokens} (async)")
                response = await asyncio.to_thread(
                    self.client.messages.create,
                    model=model,
                    max_tokens=effective_max_tokens,
                    thinking={
                        "type": "enabled",
                        "budget_tokens": self.thinking_budget
                    },
                    system=system_content if system_content else "",
                    messages=anthropic_messages,
                )
            else:
                response = await asyncio.to_thread(
                    self.client.messages.create,
                    model=model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    system=system_content if system_content else "",
                    messages=anthropic_messages,
                )

            if response is None:
                logger.error("Failed to get a response from Claude.")
                raise Exception("No response from Claude API")

            # Extract the response text
            message_text = ""
            for block in response.content:
                if hasattr(block, 'type') and block.type == "text":
                    message_text = block.text
                    break
                elif hasattr(block, 'text'):
                    message_text = block.text
                    break

            # Extract usage info - ensure all values are integers, not None
            input_tokens = getattr(response.usage, 'input_tokens', None) or 0
            output_tokens = getattr(response.usage, 'output_tokens', None) or 0
            info = {
                "prompt_tokens": input_tokens,
                "completion_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            }

            logger.info(f"# ClaudeProvider # Response received from {model}.")

            return message_text, info

        return await _generate_response_with_retry_async(
            messages,
            model,
            temperature,
            max_tokens,
        )

    def _convert_messages_to_anthropic_format(
        self, messages: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Convert messages from OpenAI format to Anthropic format.

        Handles both text and image content.
        """
        anthropic_messages = []

        for message in messages:
            role = message["role"]
            content = message["content"]

            if isinstance(content, str):
                # Simple text message
                anthropic_messages.append({
                    "role": role,
                    "content": content
                })
            elif isinstance(content, list):
                # Complex message with multiple content parts
                anthropic_content = []

                for part in content:
                    if part.get("type") == "text":
                        text = part.get("text", "")
                        if text.strip():  # Only add non-empty text
                            anthropic_content.append({
                                "type": "text",
                                "text": text
                            })
                    elif part.get("type") == "image_url":
                        # Handle image URL (base64 encoded)
                        image_url = part.get("image_url", {}).get("url", "")
                        if image_url.startswith("data:"):
                            # Extract base64 data and media type
                            # Format: data:image/jpeg;base64,<data>
                            match = re.match(r"data:(image/\w+);base64,(.+)", image_url)
                            if match:
                                media_type = match.group(1)
                                data = match.group(2)

                                # Normalize media type to Claude-accepted formats
                                media_type_map = {
                                    "image/jpg": "image/jpeg",
                                    "image/jpe": "image/jpeg",
                                    "image/jfif": "image/jpeg",
                                }
                                media_type = media_type_map.get(media_type, media_type)

                                # Default to jpeg if not a recognized format
                                valid_types = {"image/jpeg", "image/png", "image/gif", "image/webp"}
                                if media_type not in valid_types:
                                    media_type = "image/jpeg"

                                anthropic_content.append({
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": media_type,
                                        "data": data,
                                    }
                                })
                    elif part.get("type") == "image":
                        # Already in Anthropic format
                        anthropic_content.append(part)

                if anthropic_content:
                    anthropic_messages.append({
                        "role": role,
                        "content": anthropic_content
                    })

        return anthropic_messages

    def assemble_prompt(
        self, template_str: str = None, params: Dict[str, Any] = None
    ) -> List[Dict[str, Any]]:
        """Assemble a prompt from a template string and parameters."""
        if config.DEFAULT_MESSAGE_CONSTRUCTION_MODE == constants.MESSAGE_CONSTRUCTION_MODE_TRIPART:
            return self.assemble_prompt_tripartite(template_str=template_str, params=params)
        else:
            return self.assemble_prompt_tripartite(template_str=template_str, params=params)

    def assemble_prompt_tripartite(
        self, template_str: str = None, params: Dict[str, Any] = None
    ) -> List[Dict[str, Any]]:
        """
        Assemble a tripartite prompt (system, user with images, user continuation).
        """
        pattern = re.compile(r"(.+?)(?=\n\n|$)", re.DOTALL)
        paragraphs = re.findall(pattern, template_str)
        filtered_paragraphs = [p for p in paragraphs if p.strip() != '']

        # System message (first paragraph)
        system_content = filtered_paragraphs[0] if filtered_paragraphs else ""
        system_message = {
            "role": "system",
            "content": [{"type": "text", "text": system_content}]
        }

        # Find image introduction paragraph
        image_intro_idx = None
        for i, paragraph in enumerate(filtered_paragraphs):
            if constants.IMAGES_INPUT_TAG in paragraph:
                image_intro_idx = i
                break

        if image_intro_idx is None:
            # No images, simple text prompt
            user_content = "\n\n".join(filtered_paragraphs[1:])
            user_content = self._substitute_placeholders(user_content, params)
            user_message = {
                "role": "user",
                "content": [{"type": "text", "text": user_content}]
            }
            return [system_message, user_message]

        # Build user messages with images
        messages = [system_message]

        # Part 1: Before images
        part1_paragraphs = filtered_paragraphs[1:image_intro_idx]
        part1_content = "\n\n".join(part1_paragraphs)
        part1_content = self._substitute_placeholders(part1_content, params)

        # Image section
        image_input = params.get(constants.IMAGES_INPUT_TAG_NAME, [])
        user_content = [{"type": "text", "text": part1_content}] if part1_content.strip() else []

        for item in image_input:
            intro = item.get(constants.IMAGE_INTRO_TAG_NAME, "")
            path = item.get(constants.IMAGE_PATH_TAG_NAME, "")

            if intro:
                user_content.append({"type": "text", "text": intro})

            if path:
                encoded_images = encode_data_to_base64_path(path)
                for encoded_image in encoded_images:
                    # Extract base64 data and media type from data URL
                    # Format: data:image/jpeg;base64,<data>
                    if encoded_image.startswith("data:"):
                        match = re.match(r"data:(image/\w+);base64,(.+)", encoded_image)
                        if match:
                            media_type = match.group(1)
                            base64_data = match.group(2)
                        else:
                            media_type = "image/jpeg"
                            base64_data = encoded_image
                    else:
                        media_type = "image/jpeg"
                        base64_data = encoded_image

                    # Normalize media type to Claude-accepted formats
                    # Claude only accepts: image/jpeg, image/png, image/gif, image/webp
                    media_type_map = {
                        "image/jpg": "image/jpeg",
                        "image/jpe": "image/jpeg",
                        "image/jfif": "image/jpeg",
                    }
                    media_type = media_type_map.get(media_type, media_type)

                    # Default to jpeg if not a recognized format
                    valid_types = {"image/jpeg", "image/png", "image/gif", "image/webp"}
                    if media_type not in valid_types:
                        media_type = "image/jpeg"

                    user_content.append({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": base64_data,
                        }
                    })

        # Part 2: After images
        part2_paragraphs = filtered_paragraphs[image_intro_idx + 1:]
        part2_content = "\n\n".join(part2_paragraphs)
        part2_content = self._substitute_placeholders(part2_content, params)

        if part2_content.strip():
            user_content.append({"type": "text", "text": part2_content})

        if user_content:
            messages.append({"role": "user", "content": user_content})

        return messages

    def _substitute_placeholders(self, text: str, params: Dict[str, Any]) -> str:
        """Substitute placeholders in text with parameter values."""
        if not params:
            return text

        placeholder_pattern = re.compile(r"<\$([^\$]+)\$>")

        def replace_match(match):
            key = match.group(1)
            value = params.get(key, "")
            if isinstance(value, (list, dict)):
                return json.dumps(value)
            return str(value) if value else ""

        return placeholder_pattern.sub(replace_match, text)
