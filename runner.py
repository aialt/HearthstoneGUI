import argparse
import importlib

from agent.config import Config
from agent.gameio import GameManager
from agent.log import Logger

config = Config()
logger = Logger()


def main(args):

    # Choose shared or specific runner
    if config.env_shared_runner is not None and len(config.env_shared_runner) > 0:
        runner_key = config.env_shared_runner.lower()
    else:
        runner_key = config.env_short_name.lower()

    # Load the runner module
    runner_module = importlib.import_module(f'agent.runner.{runner_key}_runner')
    entry = getattr(runner_module, 'entry')

    # Run the entry
    entry(args)


def get_args_parser():

    parser = argparse.ArgumentParser("Agent Runner")
    parser.add_argument("--llmProviderConfig", type=str, default="./conf/openai_config.json", help="The path to the LLM provider config file")
    parser.add_argument("--embedProviderConfig", type=str, default="./conf/openai_config.json", help="The path to the embedding model provider config file")
    parser.add_argument("--envConfig", type=str, default="./conf/env_config_outlook.json", help="The path to the environment config file")
    return parser


if __name__ == '__main__':
    parser = get_args_parser()
    args = parser.parse_args()

    config.load_env_config(args.envConfig)
    config.set_fixed_seed()

    main(args)
