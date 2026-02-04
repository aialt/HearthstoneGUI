# HearthstoneGUI

A GUI agent that plays Hearthstone using Large Language Models (LLMs).

## Installation

### Requirements
- Python 3.10
- Hearthstone (1920x1080 resolution)

### Setup

```bash
# Create conda environment
conda create --name hearthstone-agent python=3.10
conda activate hearthstone-agent

# Install dependencies
pip install -r requirements.txt
```

## Configuration

Create a `.env` file in the root directory with your API keys:

```
OA_OPENAI_KEY = "your-openai-api-key"
ANTHROPIC_API_KEY = "your-anthropic-api-key"
```

## Running Experiments

```bash
# Run agent
python runner.py --envConfig "./conf/env_config_hearthstone.json"

# Run a specific experiment
python scripts/experiment_runner.py --experiment full_agent_gpt4o

# List available experiments
python scripts/experiment_runner.py --list

```

## Output

Experiment results are saved in the `runs/` directory:
- `runs/metrics/` - Game metrics
- `runs/game_data/` - Detailed action data
- `runs/experiment_metrics/` - Experiment summaries

## Analysis Scripts

```bash
# Analyze run metrics
python scripts/analyze_run_metrics.py

# Analyze results
python scripts/analyze_results.py

# Analyze research data
python scripts/analyze_research_data.py runs/<timestamp>/research_data
```
