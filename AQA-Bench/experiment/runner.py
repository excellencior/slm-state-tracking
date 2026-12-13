"""
Experiment runner with setter/executor pattern.

Usage:
    from experiment.models.qwen35_4b import Qwen35_4B
    from experiment.runner import Experiment

    exp = Experiment(model=Qwen35_4B(), num_instances=300)

    # Setter — configure tasks
    exp.add_task("bfs", difficulty="normal", thinking=True)
    exp.add_task("dfs", difficulty="hard", thinking=False)

    # Executor — run all configured tasks
    exp.run(resume=True, save_period=1)

    # Or run a single task directly (setter + executor in one call)
    exp.run_task("bfs", difficulty="normal", thinking=True)
"""

from __future__ import annotations

import json
import os
import os.path as osp
import time
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

from loguru import logger

from experiment.models.base import BaseModelConfig


@dataclass
class TaskSpec:
    """Specification for a single task to run."""
    task: str
    difficulty: str = "normal"
    thinking: bool = False
    condition: str = "raw"  # raw|recency_repeat|registry|vi (vi is SSV's frozen ID)
    history_policy: str = "retain"  # retain|clear_injection

    @property
    def condition_name(self) -> str:
        """Stable, explicit task-cell identifier used in summaries and logs."""
        return f"{self.task}/{self.difficulty}/{self.condition}/{self.history_policy}"

    def __repr__(self):
        return (
            f"TaskSpec({self.task}, {self.difficulty}, thinking={self.thinking}, "
            f"condition={self.condition}, history_policy={self.history_policy})"
        )


def _get_benchmark_config(task: str, difficulty: str):
    """Get the appropriate benchmark config for a task + difficulty."""
    from aqa.core.benchmarks import (
        BINARY_SEARCH_CONFIG, HARD_BINARY_SEARCH_CONFIG,
        BFS_CONFIG, HARD_BFS_CONFIG,
        DFS_CONFIG, HARD_DFS_CONFIG,
    )

    configs = {
        ("binary_search", "normal"): (BINARY_SEARCH_CONFIG, "binary_search_0.json"),
        ("binary_search", "hard"):   (HARD_BINARY_SEARCH_CONFIG, "hard_binary_search_0.json"),
        ("bfs", "normal"):           (BFS_CONFIG, "bfs_0.json"),
        ("bfs", "hard"):             (HARD_BFS_CONFIG, "hard_bfs_0.json"),
        ("dfs", "normal"):           (DFS_CONFIG, "dfs_0.json"),
        ("dfs", "hard"):             (HARD_DFS_CONFIG, "hard_dfs_0.json"),
    }

    key = (task, difficulty)
    if key not in configs:
        raise ValueError(f"Unknown task/difficulty: {key}. Available: {list(configs.keys())}")
    return configs[key]


class Experiment:
    """Experiment runner with setter/executor pattern.

    Composes model config × task × difficulty × thinking into runnable
    experiments. Each call to add_task() registers a task; run() executes
    all registered tasks sequentially.
    """

    VALID_TASKS = {"binary_search", "bfs", "dfs"}
    VALID_DIFFICULTIES = {"normal", "hard"}
    VALID_CONDITIONS = {"raw", "recency_repeat", "registry", "vi"}
    VALID_HISTORY_POLICIES = {"retain", "clear_injection", "memory_only", "no_history"}

    def __init__(
        self,
        model: BaseModelConfig,
        num_instances: int = 300,
        output_base: str = "results",
        dataset_indices: Optional[Dict[Tuple[str, str], Sequence[int]]] = None,
        system_instructions: Optional[Dict[str, str]] = None,
        trajectory_concurrency: int = 1,
        include_dfs_stack: bool = True,
        include_bfs_queue: bool = False,
        retry_observation_policy: str = "legacy_feedback_only",
    ):
        self.include_dfs_stack = include_dfs_stack
        self.include_bfs_queue = include_bfs_queue
        self.retry_observation_policy = retry_observation_policy
        self.model = model
        self.num_instances = num_instances
        self.output_base = output_base
        self.dataset_indices = {
            key: list(indices) for key, indices in (dataset_indices or {}).items()
        }
        self.system_instructions = dict(system_instructions or {})
        if trajectory_concurrency <= 0:
            raise ValueError("trajectory_concurrency must be positive")
        self.trajectory_concurrency = trajectory_concurrency
        self._tasks: List[TaskSpec] = []
        self._results: dict = {}

    # ── Setter ───────────────────────────────────────────────────

    def add_task(
        self, task: str, difficulty: str = "normal", thinking: bool = False,
        condition: str = "raw", history_policy: str = "retain",
    ) -> "Experiment":
        """Register a task to run. Chainable."""
        if task not in self.VALID_TASKS:
            raise ValueError(f"Unknown task {task!r}. Choose from: {self.VALID_TASKS}")
        if difficulty not in self.VALID_DIFFICULTIES:
            raise ValueError(f"Unknown difficulty {difficulty!r}. Choose from: {self.VALID_DIFFICULTIES}")
        if condition not in self.VALID_CONDITIONS:
            raise ValueError(f"Unknown condition {condition!r}. Choose from: {self.VALID_CONDITIONS}")
        if history_policy not in self.VALID_HISTORY_POLICIES:
            raise ValueError(
                f"Unknown history policy {history_policy!r}. "
                f"Choose from: {self.VALID_HISTORY_POLICIES}"
            )

        self._tasks.append(TaskSpec(
            task=task,
            difficulty=difficulty,
            thinking=thinking,
            condition=condition,
            history_policy=history_policy,
        ))
        return self  # enable chaining

    def add_all_tasks(
        self, thinking: bool = False, condition: str = "raw", history_policy: str = "retain"
    ) -> "Experiment":
        """Register all tasks at both difficulties. Convenience method."""
        for task in ["binary_search", "bfs", "dfs"]:
            for difficulty in ["normal", "hard"]:
                self.add_task(task, difficulty, thinking, condition, history_policy)
        return self

    def clear_tasks(self) -> "Experiment":
        """Remove all registered tasks."""
        self._tasks.clear()
        return self

    # ── Executor ─────────────────────────────────────────────────

    def run(
        self,
        resume: bool = False,
        save_period: int = 1,
        output_dir: Optional[str] = None,
        stop_after_instances: Optional[int] = None,
    ) -> dict:
        """Execute all registered tasks sequentially.

        Args:
            resume: Skip completed tasks and resume from last checkpoint.
            save_period: Save checkpoint every N instances.
            output_dir: Override output directory. Default: results/<model>_<timestamp>

        Returns:
            Dict of {condition/task: {metric, full_result}} for all completed tasks.
        """
        if not self._tasks:
            raise RuntimeError("No tasks registered. Call add_task() first.")

        # Resolve output directory
        if output_dir is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = osp.join(
                self.output_base,
                f"{self.model.name}_{timestamp}",
            )

        logger.info(f"Experiment: {self.model}")
        logger.info(f"Output: {output_dir}")
        logger.info(f"Tasks: {len(self._tasks)}")

        # Group tasks by condition (thinking mode × difficulty)
        # so we build the model once per condition
        from itertools import groupby

        sorted_tasks = sorted(
            self._tasks,
            key=lambda t: (t.thinking, t.difficulty, t.condition, t.history_policy),
        )
        all_results = {}
        t_start = time.time()
        remaining_instances = stop_after_instances
        processed_instances = 0

        for (thinking, difficulty, inj_condition, history_policy), group in groupby(
            sorted_tasks,
            key=lambda t: (t.thinking, t.difficulty, t.condition, t.history_policy),
        ):
            tasks_in_group = list(group)
            group_name = f"{difficulty}/{inj_condition}/{history_policy}"

            # Sequential mode reuses one session. Concurrent mode creates an
            # isolated session per worker inside _run_single.
            model = (
                self.model.build_vllm_model(thinking=thinking)
                if self.trajectory_concurrency == 1
                else None
            )
            logger.info(f"\n{'='*60}")
            logger.info(f"  Cell group: {group_name}")
            logger.info(f"  Model: {self.model.model_id} (thinking={thinking})")
            logger.info(f"  Trajectory concurrency: {self.trajectory_concurrency}")
            logger.info(f"{'='*60}")

            for spec in tasks_in_group:
                if remaining_instances is not None and remaining_instances <= 0:
                    logger.info("  Segment budget exhausted before the next task.")
                    return {
                        "status": "segment_complete",
                        "condition": inj_condition,
                        "task": spec.task,
                        "completed": 0,
                        "total": self.num_instances,
                        "processed": stop_after_instances - remaining_instances,
                    }
                result = self._run_single(
                    model=model,
                    spec=spec,
                    output_dir=output_dir,
                    resume=resume,
                    save_period=save_period,
                    stop_after_instances=remaining_instances,
                )
                if result is not None:
                    if result.get("incomplete"):
                        logger.info(
                            f"  Segment limit reached at {result['completed']}/"
                            f"{result['total']} instances for {spec.task}."
                        )
                        return {
                            "status": "segment_complete",
                            "condition": inj_condition,
                            "task": spec.task,
                            "completed": result["completed"],
                            "total": result["total"],
                            "processed": processed_instances + result["processed"],
                        }
                    processed_instances += result["processed"]
                    key = spec.condition_name
                    all_results[key] = result
                    if remaining_instances is not None:
                        remaining_instances -= result["processed"]

        total_time = time.time() - t_start
        self._save_experiment_summary(output_dir, all_results, total_time)

        logger.info(f"\n{'='*60}")
        logger.info(f"  All done in {total_time:.1f}s")
        logger.info(f"  Results saved to: {output_dir}")
        for key, r in all_results.items():
            logger.info(f"  {key}: {r['metric']}")
        logger.info(f"{'='*60}")

        self._results = all_results
        return all_results

    def run_task(
        self,
        task: str,
        difficulty: str = "normal",
        thinking: bool = False,
        resume: bool = False,
        save_period: int = 1,
        output_dir: Optional[str] = None,
        condition: str = "raw",
        history_policy: str = "retain",
        stop_after_instances: Optional[int] = None,
    ) -> dict:
        """Setter + executor in one call. Runs a single task immediately."""
        self.clear_tasks()
        self.add_task(task, difficulty, thinking, condition, history_policy)
        return self.run(
            resume=resume,
            save_period=save_period,
            output_dir=output_dir,
            stop_after_instances=stop_after_instances,
        )

    # ── Internal ─────────────────────────────────────────────────

    def _run_single(
        self,
        model,
        spec: TaskSpec,
        output_dir: str,
        resume: bool,
        save_period: int,
        stop_after_instances: Optional[int],
    ) -> Optional[dict]:
        """Run one explicit task/difficulty/condition/history cell."""
        from aqa.core.base_config import BASE_CONFIG
        from aqa.benchmarks import build_benchmark

        task_output_dir = osp.join(
            output_dir,
            "cells",
            spec.task,
            spec.difficulty,
            spec.condition,
            spec.history_policy,
        )
        os.makedirs(task_output_dir, exist_ok=True)

        logger.info(f"\n{'='*60}")
        logger.info(f"  Task: {spec.task} ({spec.difficulty})")
        logger.info(f"  Instances: {self.num_instances}")
        logger.info(f"  Output: {task_output_dir}")
        logger.info(f"{'='*60}")

        # Skip if already complete
        final_result_path = osp.join(task_output_dir, "results_final.json")
        if resume and osp.isfile(final_result_path):
            logger.info(f"  Skipping {spec.task} — results_final.json already exists")
            try:
                with open(final_result_path) as f:
                    full_result = json.load(f)
                return {
                    "metric": full_result.get("metric", {}),
                    "full_result": full_result,
                    "processed": 0,
                }
            except Exception:
                return None

        # Build benchmark config
        bench_config, dataset_file = _get_benchmark_config(spec.task, spec.difficulty)
        config = deepcopy(BASE_CONFIG)

        # Create state injector for this condition
        from aqa.state_injection import make_injector
        injector = make_injector(
            spec.condition, include_dfs_stack=self.include_dfs_stack,
            include_bfs_queue=self.include_bfs_queue,
        )

        config.update(
            BENCHMARK=dict(
                bench_config,
                DATASET_FILE=dataset_file,
                SAVE_PERIOD=save_period,
                EXP_NAME=None,
                OUTPUT_DIR=task_output_dir,
                INJECTOR=injector,
                HISTORY_POLICY=spec.history_policy,
                PRESERVE_ASSISTANT_RESPONSE=True,
                DATASET_INDICES=self.dataset_indices.get((spec.task, spec.difficulty)),
                SYSTEM_INSTRUCTION=self.system_instructions.get(spec.task),
            ),
            EVAL=dict(
                TIMES=self.num_instances,
                NUM_EXAMPLES=0,
                TEACHER_FORCING=False,
                WEAK_TG_CHANCES=0,
                RESUME=resume,
                STOP_AFTER_INSTANCES=stop_after_instances,
            ),
        )

        if spec.task in {"bfs", "dfs"}:
            config["BENCHMARK"]["RETRY_OBSERVATION_POLICY"] = self.retry_observation_policy
        benchmark = build_benchmark(config)
        try:
            if model is not None:
                model.reset()
            starting_instances = 0
            if resume and benchmark._if_ckpt_exist():
                saved_results, _ = benchmark._load_ckpt()
                starting_instances = len(saved_results)

            eval_config = dict({k.lower(): v for k, v in deepcopy(config.EVAL).items()})
        except Exception:
            benchmark.close()
            raise

        try:
            if self.trajectory_concurrency == 1:
                metric, full_result = benchmark.test_with_examples(model, **eval_config)
            else:
                worker_config = deepcopy(config)
                worker_config.BENCHMARK.SAVE_PERIOD = -1
                worker_config.BENCHMARK.OUTPUT_DIR = None
                worker_config.BENCHMARK.VERBOSE = False

                def worker_factory():
                    return (
                        build_benchmark(worker_config),
                        self.model.build_vllm_model(thinking=spec.thinking),
                    )

                metric, full_result = benchmark.test_with_examples_concurrent(
                    worker_factory=worker_factory,
                    max_workers=self.trajectory_concurrency,
                    thinking=spec.thinking,
                    **eval_config,
                )
            logger.info(f"  {spec.task} metrics: {metric}")

            return {
                "metric": metric,
                "full_result": full_result,
                "processed": len(full_result["single_results"]) - starting_instances,
            }

        except Exception as exc:
            from aqa.benchmarks.benchmark import SegmentLimitReached

            if isinstance(exc, SegmentLimitReached):
                return {
                    "incomplete": True,
                    "completed": exc.completed,
                    "total": exc.total,
                    "processed": exc.processed,
                }
            logger.error(f"  Error on {spec.task}: {exc}")
            raise
        finally:
            benchmark.close()

    def _save_experiment_summary(self, output_dir, all_results, total_time):
        """Save top-level experiment summary."""
        summary = {
            "model": self.model.model_id,
            "model_short": self.model.name,
            "timestamp": datetime.now().isoformat(),
            "total_time_seconds": total_time,
            "num_instances": self.num_instances,
            "trajectory_concurrency": self.trajectory_concurrency,
            "run_config": self.model.get_run_config(),
            "tasks": list(all_results.keys()),
            "metrics": {k: r["metric"] for k, r in all_results.items()},
        }
        summary_path = osp.join(output_dir, "summary.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)
