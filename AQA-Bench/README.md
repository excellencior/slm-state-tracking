# AQA-Bench

Official Implementation for **AQA-Bench: An Interactive Benchmark for Evaluating LLMs' Sequential Reasoning Ability in Algorithmic Environments**.

---

## Overview

AQA-Bench evaluates Large Language Models on interactive sequential reasoning tasks, including:
- **Binary Search** (`binary_search`)
- **Breadth-First Search** (`bfs`)
- **Depth-First Search** (`dfs`)

The benchmark supports both `normal` and `hard` difficulty levels and provides a framework-style evaluation pipeline via `main.py` that connects to a running `vllm serve` instance.

---

## Getting Started

### Installation

Make sure you have the required dependencies installed:

```bash
pip install -e .
pip install vllm loguru openai
```

---

## Running Models with vLLM

AQA-Bench uses a **two-step workflow**: start a `vllm serve` instance first, then run the benchmark against it via the OpenAI-compatible API.

### Step 1: Start the vLLM Server

You can print the exact serve command for any configured model:

```bash
python main.py --model qwen35_4b --print-server-command
```

Or start the server manually. Use `--reasoning-parser` for reasoning models to properly separate `<think>` tags from the final answer.

#### Qwen 3.5 4B
```bash
vllm serve Qwen/Qwen3.5-4B \
  --reasoning-parser qwen3 \
  --language-model-only \
  --enable-prefix-caching \
  --gpu-memory-utilization 0.90 \
  --max-model-len 32768
```

#### Gemma 4 E4B
```bash
vllm serve google/gemma-4-e4b-it \
  --reasoning-parser gemma4 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 32768
```

---

### Step 2: Run the Benchmark

List available model configs:

```bash
python main.py --list-models
```

Run evaluations:

#### Quick Test (Binary Search, 10 instances)
```bash
python main.py \
  --model qwen35_4b \
  --tasks binary_search \
  -n 10
```

#### Run All Tasks (BFS, DFS, Binary Search)
```bash
python main.py \
  --model qwen35_4b \
  --tasks bfs dfs binary_search \
  -n 300
```

#### Run with Thinking Mode Enabled
```bash
python main.py \
  --model qwen35_4b \
  --tasks bfs dfs binary_search \
  --difficulty normal \
  --thinking \
  -n 300
```

#### Run Hard Difficulty with Resume
```bash
python main.py \
  --model qwen35_4b \
  --tasks bfs dfs binary_search \
  --difficulty hard \
  --thinking \
  -n 300 \
  --resume \
  --save_period 1
```

---

### Python API

```python
from experiment.models.qwen35_4b import Qwen35_4B
from experiment.runner import Experiment

exp = Experiment(model=Qwen35_4B(), num_instances=300)

# Setter — register tasks
exp.add_task("bfs", difficulty="normal", thinking=True)
exp.add_task("dfs", difficulty="hard", thinking=False)

# Executor — run all registered tasks
exp.run(resume=True, save_period=1)

# Or run a single task directly
exp.run_task("bfs", difficulty="normal", thinking=True)
```

---

### Model-Specific Notes

#### Qwen 3.5 / Qwen 3 (Hybrid Thinking)
- **Server**: Use `--reasoning-parser qwen3`. This separates thinking content from the final answer. Without it, the model intermittently dumps untagged `Thinking Process:` essays.
- **Client**: Use `--thinking` to enable thinking mode, or omit to disable.
- **Params**: `top_k=20`, `top_p=0.95`, `presence_penalty=1.5` (from Qwen3.5 model card).

#### Gemma 4 (Hybrid Thinking)
- **Server**: Use `--reasoning-parser gemma4`.
- **Client**: Use `--thinking` to request thinking per-run.

---

## Architecture

```
AQA-Bench/
├── main.py                      # Entry point
├── experiment/                  # Experiment definitions (user-facing)
│   ├── runner.py                #   Experiment class (setter/executor)
│   ├── models/                  #   Model param configs (Qwen, Gemma)
│   └── server/                  #   vLLM serve command configs
├── aqa/                         # Core benchmark library
│   ├── benchmarks/              #   Task implementations
│   ├── core/                    #   Config class + base defaults
│   ├── models/                  #   Model wrappers (VLLMModel, oracles)
│   └── utils/                   #   Helpers
├── docker/                      # Docker deployment
│   ├── Dockerfile.client        #   Client image
│   ├── docker-compose.yml       #   Server + client orchestration
│   ├── docker-bake.hcl          #   Build config
│   └── .env.example             #   Environment template
├── datasets/                    # Task JSON data
├── results/                     # Outputs
└── scripts/                     # Shell scripts
```

### Adding a New Model

1. Create `experiment/models/my_model.py` — subclass `BaseModelConfig`
2. Create `experiment/server/my_model.py` — subclass `BaseServerConfig`
3. Register both in their respective `__init__.py`

---

## Docker

### Setup

```bash
cd docker
cp .env.example .env
# Edit .env — set MODEL_PATH to your model folder name inside ../models/
```

### Usage

```bash
# Full pipeline (server starts → model loads → client runs)
docker compose up

# Server only (for local testing with main.py)
docker compose up vllm-server

# Switch model on the fly
MODEL_PATH=qwen3.5-0.8b AQA_MODEL_CONFIG=qwen35_08b docker compose up

# Tear down
docker compose down
```

### Connecting to a Local Server

Edit `.env`:
```env
SERVER_ADDR=http://host.docker.internal:8000/v1
```
Then run only the client:
```bash
docker compose run aqa-client
```

---

### Command-Line Arguments Reference

#### `main.py`

| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--model` | `str` | *(Required)* | Model config name (e.g., `qwen35_4b`, `gemma4_e4b`) |
| `--tasks` | `list` | — | Tasks to run: `binary_search`, `bfs`, `dfs` |
| `--difficulty` | `str` | `normal` | Difficulty level (`normal` or `hard`) |
| `--thinking` | `flag` | `False` | Enable thinking mode for hybrid models |
| `--all` | `flag` | `False` | Run all tasks at both difficulties |
| `-n`, `--num_instances` | `int` | `300` | Number of test instances per task |
| `--resume` | `flag` | `False` | Resume from checkpoint, skip completed tasks |
| `--save_period` | `int` | `1` | Save checkpoint every N instances |
| `--output_dir` | `str` | Auto | Custom output directory |
| `--api_base` | `str` | `http://localhost:8000/v1` | vLLM server API base URL |
| `--list-models` | `flag` | — | List available model configs and exit |
| `--print-server-command` | `flag` | — | Print vLLM serve command for the model and exit |

---

## Results Output

Results are saved under `results/<model_name>_<timestamp>/<condition>/<task>/`:
- `results_final.json`: Final results with metrics and conversation traces.
- `results_interim.json`: Incremental checkpoint (updated every `--save_period` instances).
- `summary.json`: Aggregate metrics per condition and experiment.
- `<task>_results.json`: Per-task results at the condition level.

---

## Acknowledgements

This work is partially supported by a gift from Open Philanthropy. We thank the Center for AI Safety, the Microsoft Accelerate Foundation Models Research Program, the OpenAI Researcher Access Program, and the Google Cloud Research Credits Program for supporting our computing needs.
