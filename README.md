# slm-state-tracking

Code and data for the paper *State Tracking and Decision Reliability in Small Language Models: Evidence from Multi-Turn Graph Tasks*.

We run four small language models (Qwen3-1.7B, Qwen3.5-2B, Qwen3.5-4B, Gemma-4-E4B-IT) on multi-turn BFS and DFS tasks from AQA-Bench and compare state reminders written by the environment with memory written by the model, under different history policies. The study has 96,000 episodes; an LLM judge rated 9,600 of them.

## Contents

- `AQA-Bench/` - the task environment, modified for this study (its own license applies)
- `setup/` - prompts, configs, and scripts used to run the models and the judge
- `analysis/` - analysis scripts and notes
- `data/summaries/` - per-cell outcome tables and judge summaries
- `data/judgments/`, `data/judgment_repeats/` - judge ratings and repeat ratings
- `data/inventory/` - index of every episode and file
- `tools/` - release checker and episode lookup

## Large data

The full episode logs (`data/raw/`), the judge inputs (`data/judge_inputs/`) and an excluded earlier run (`data/excluded_prior_memory_protocol/`) are on Zenodo: [10.5281/zenodo.25162033](https://doi.org/10.5281/zenodo.25162033). Download the `.tar` files and unpack them in this folder, for example `tar -xf raw.tar`. Then check everything with:

```bash
python3 tools/verify_release.py
```

`data/README.md` maps the labels in the data files to the names used in the paper.

## License

MIT for the code in this repository. AQA-Bench keeps its own license.
