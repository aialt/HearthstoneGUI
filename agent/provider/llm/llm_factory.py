from agent.provider.llm.openai import OpenAIProvider
from agent.provider.llm.claude_provider import ClaudeProvider
from agent.utils import Singleton
from agent.utils.json_utils import load_json
from agent.utils.file_utils import assemble_project_path


class LLMFactory(metaclass=Singleton):

    def __init__(self):
        self._builders = {}

    def _is_new_claude_config(self, config_path: str) -> bool:
        """Check if the config uses the new simple API key format."""
        try:
            path = assemble_project_path(config_path)
            conf = load_json(path)
            # New format has 'api_key_var', old format has 'ak_var' and 'sk_var'
            return 'api_key_var' in conf
        except:
            return False

    def create(self, llm_provider_config_path, embed_provider_config_path, **kwargs):

        llm_provider = None
        embed_provider = None

        key = llm_provider_config_path

        if "openai" in key or "gpt" in key:
            llm_provider = OpenAIProvider()
            llm_provider.init_provider(llm_provider_config_path)
            embed_provider = llm_provider
        elif "claude" in key:
            # Use new ClaudeProvider with simple API key
            llm_provider = ClaudeProvider()
            llm_provider.init_provider(llm_provider_config_path)
            # Claude doesn't support embeddings, use OpenAI
            embed_provider = OpenAIProvider()
            embed_provider.init_provider(embed_provider_config_path)

        if not llm_provider or not embed_provider:
            raise ValueError(key)

        return llm_provider, embed_provider
