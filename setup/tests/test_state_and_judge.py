from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from setup.llm_judge.agy_runner import (
    FROZEN_PROMPT_SHA256,
    FROZEN_SCHEMA_SHA256,
    PROMPT_PATH,
    SCHEMA_PATH,
    _sha256,
    _extract_judgment,
    _timeout_seconds,
    prepare_trajectory,
    verify_frozen_contract,
)
from setup.llm_judge.pipeline import _find_forbidden, _transient_agy_error, run_campaign
from setup.llm_judge.schemas import JUDGE_SCHEMA_VERSION, validate_judgment


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "AQA-Bench"))

from aqa.state_injection import RegistryInjector, TraversalState, make_injector  # noqa: E402


def _install_vllm_wrapper_test_doubles() -> None:
    """Allow wrapper-level transcript tests without a local GPU/client install."""
    if "loguru" not in sys.modules:
        loguru = types.ModuleType("loguru")
        loguru.logger = types.SimpleNamespace(
            add=lambda *args, **kwargs: None,
            remove=lambda *args, **kwargs: None,
            info=lambda *args, **kwargs: None,
            warning=lambda *args, **kwargs: None,
            error=lambda *args, **kwargs: None,
        )
        sys.modules["loguru"] = loguru
    if "networkx" not in sys.modules:
        sys.modules["networkx"] = types.ModuleType("networkx")
    if "openai" not in sys.modules:
        openai = types.ModuleType("openai")

        class FakeCompletions:
            def create(self, **kwargs):
                message = types.SimpleNamespace(
                    content="Reasoning retained in visible reply. \\boxed{1}",
                    reasoning_content="hidden parser trace",
                )
                return types.SimpleNamespace(
                    choices=[types.SimpleNamespace(message=message)],
                    usage=types.SimpleNamespace(model_dump=lambda: {"total_tokens": 7}),
                )

        class FakeOpenAI:
            def __init__(self, **kwargs):
                self.chat = types.SimpleNamespace(completions=FakeCompletions())

        openai.OpenAI = FakeOpenAI
        sys.modules["openai"] = openai


class StateAndJudgeTests(unittest.TestCase):
    def test_terminal_valid_judgment_wins_over_progress_copy_after_stream_error(self):
        final = {
            "schema_version": "llm_judge",
            "trajectory_id": "abc",
            "scores": {
                "state_tracking_quality": 3,
                "algorithmic_reasoning_action_coherence": 3,
                "history_feedback_use": 3,
                "visible_response_quality": 3,
            },
            "dominant_failure": "none",
            "first_reasoning_failure_turn": None,
            "evidence_turns": [0],
            "confidence": 0.8,
            "rationale": "Complete terminal judgment.",
        }
        progress = {**final, "toolAction": "Completing evaluation"}
        events = [
            {"step_update": {"content": progress}},
            {"result": {"status": "ERROR", "structured_output": final}},
        ]
        self.assertEqual(_extract_judgment(events), final)

    def test_llm_judge_prompt_and_schema_match_frozen_previous_contract(self):
        verify_frozen_contract()
        self.assertEqual(_sha256(PROMPT_PATH), FROZEN_PROMPT_SHA256)
        self.assertEqual(_sha256(SCHEMA_PATH), FROZEN_SCHEMA_SHA256)

    def test_judge_timeout_duration_parser(self):
        self.assertEqual(_timeout_seconds("90s"), 90)
        self.assertEqual(_timeout_seconds("15m"), 900)
        self.assertEqual(_timeout_seconds("1h"), 3600)
        with self.assertRaises(ValueError):
            _timeout_seconds("later")

    def test_judge_campaign_executes_only_unfinished_items(self):
        with tempfile.TemporaryDirectory() as temporary:
            campaign_dir = Path(temporary)
            packages = []
            for blind_id in ("done", "todo-1", "todo-2"):
                package = campaign_dir / "packages" / blind_id
                package.mkdir(parents=True)
                (package / "judge_input.json").write_text(
                    '{"trajectory_id": "' + blind_id + '"}', encoding="utf-8"
                )
                (package / "objective_metrics.withheld.json").write_text(
                    "{}", encoding="utf-8"
                )
                (package / "submitted_prompt.txt").write_text("prompt", encoding="utf-8")
                packages.append({"blind_id": blind_id, "package": f"packages/{blind_id}"})
            (campaign_dir / "campaign.json").write_text(
                json.dumps({"package_count": 3, "packages": packages}),
                encoding="utf-8",
            )
            completed = campaign_dir / "judgments/done/attempt_001"
            completed.mkdir(parents=True)
            (completed / "judgment.json").write_text("{}", encoding="utf-8")

            with patch("setup.llm_judge.pipeline.execute_prepared", return_value=0) as execute:
                result = run_campaign(
                    campaign_dir,
                    model="judge",
                    agy="agy",
                    timeout="1m",
                    effort=None,
                    limit=None,
                    repeat_pass=False,
                    repeat_fraction=0.1,
                    cell_filters={},
                )

            self.assertEqual(execute.call_count, 2)
            self.assertEqual(result["skipped"], 1)
            self.assertEqual(result["completed"], 2)

    def test_judge_campaign_retries_hard_timeout_automatically(self):
        with tempfile.TemporaryDirectory() as temporary:
            campaign_dir = Path(temporary)
            package = campaign_dir / "packages" / "todo"
            package.mkdir(parents=True)
            (package / "judge_input.json").write_text(
                '{"trajectory_id": "todo"}', encoding="utf-8"
            )
            (package / "objective_metrics.withheld.json").write_text("{}", encoding="utf-8")
            (package / "submitted_prompt.txt").write_text("prompt", encoding="utf-8")
            (campaign_dir / "campaign.json").write_text(
                json.dumps({
                    "package_count": 1,
                    "packages": [{"blind_id": "todo", "package": "packages/todo"}],
                }),
                encoding="utf-8",
            )

            def timeout_then_succeed(args, judge_input, objective, prompt, output_dir):
                if not (output_dir / "provenance.json").exists():
                    (output_dir / "agy_stderr.log").write_text("timeout", encoding="utf-8")
                    (output_dir / "provenance.json").write_text("{}", encoding="utf-8")
                    return 124
                return 0

            with patch(
                "setup.llm_judge.pipeline.execute_prepared",
                side_effect=timeout_then_succeed,
            ) as execute:
                result = run_campaign(
                    campaign_dir,
                    model="judge",
                    agy="agy",
                    timeout="1m",
                    effort=None,
                    limit=None,
                    repeat_pass=False,
                    repeat_fraction=0.1,
                    timeout_retries=2,
                    retry_delay=0,
                    cell_filters={},
                )

            self.assertEqual(execute.call_count, 2)
            self.assertEqual(result["completed"], 1)
            retry_dir = campaign_dir / "judgments/todo/attempt_001/timeout_retries/retry_001"
            self.assertEqual((retry_dir / "agy_stderr.log").read_text(), "timeout")

    def test_judge_campaign_runs_three_distinct_calls_concurrently(self):
        with tempfile.TemporaryDirectory() as temporary:
            campaign_dir = Path(temporary)
            packages = []
            for blind_id in ("one", "two", "three"):
                package = campaign_dir / "packages" / blind_id
                package.mkdir(parents=True)
                (package / "judge_input.json").write_text(
                    json.dumps({"trajectory_id": blind_id}), encoding="utf-8"
                )
                (package / "objective_metrics.withheld.json").write_text("{}", encoding="utf-8")
                (package / "submitted_prompt.txt").write_text("prompt", encoding="utf-8")
                packages.append({"blind_id": blind_id, "package": f"packages/{blind_id}"})
            (campaign_dir / "campaign.json").write_text(
                json.dumps({"package_count": 3, "packages": packages}), encoding="utf-8"
            )
            barrier = threading.Barrier(3, timeout=3)
            seen = set()

            def fake_call(args, judge_input, objective, prompt, output_dir):
                seen.add(judge_input["trajectory_id"])
                barrier.wait()
                return 0

            with patch("setup.llm_judge.pipeline.execute_prepared", side_effect=fake_call):
                result = run_campaign(
                    campaign_dir,
                    model="judge",
                    agy="agy",
                    timeout="1m",
                    effort=None,
                    limit=None,
                    repeat_pass=False,
                    repeat_fraction=0.1,
                    workers=3,
                    cell_filters={},
                )

            self.assertEqual(seen, {"one", "two", "three"})
            self.assertEqual(result["completed"], 3)
            for blind_id in seen:
                self.assertEqual(
                    json.loads((campaign_dir / "judgments" / blind_id / "attempt_001"
                                / "attempt_status.json").read_text())["state"],
                    "complete",
                )

    def test_judge_campaign_reports_quota_exhaustion_for_launcher_wait(self):
        with tempfile.TemporaryDirectory() as temporary:
            campaign_dir = Path(temporary)
            package = campaign_dir / "packages" / "todo"
            package.mkdir(parents=True)
            (package / "judge_input.json").write_text(
                '{"trajectory_id": "todo"}', encoding="utf-8"
            )
            (package / "objective_metrics.withheld.json").write_text("{}", encoding="utf-8")
            (package / "submitted_prompt.txt").write_text("prompt", encoding="utf-8")
            (campaign_dir / "campaign.json").write_text(
                json.dumps({
                    "package_count": 1,
                    "packages": [{"blind_id": "todo", "package": "packages/todo"}],
                }),
                encoding="utf-8",
            )

            def quota_failure(args, judge_input, objective, prompt, output_dir):
                (output_dir / "agy_stderr.log").write_text(
                    "You've reached your 5-hour limit. Try again later.", encoding="utf-8"
                )
                return 1

            with patch(
                "setup.llm_judge.pipeline.execute_prepared", side_effect=quota_failure
            ):
                result = run_campaign(
                    campaign_dir,
                    model="judge",
                    agy="agy",
                    timeout="1m",
                    effort=None,
                    limit=None,
                    repeat_pass=False,
                    repeat_fraction=0.1,
                    retry_delay=0,
                    cell_filters={},
                )

            self.assertEqual(result["state"], "quota_exhausted")
            status = json.loads(
                (campaign_dir / "judgments/todo/attempt_001/attempt_status.json").read_text()
            )
            self.assertEqual(status["state"], "waiting_for_quota")

    def test_judge_campaign_retries_transient_certificate_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            campaign_dir = Path(temporary)
            package = campaign_dir / "packages" / "todo"
            package.mkdir(parents=True)
            (package / "judge_input.json").write_text(
                '{"trajectory_id": "todo"}', encoding="utf-8"
            )
            (package / "objective_metrics.withheld.json").write_text("{}", encoding="utf-8")
            (package / "submitted_prompt.txt").write_text("prompt", encoding="utf-8")
            (campaign_dir / "campaign.json").write_text(
                json.dumps({
                    "package_count": 1,
                    "packages": [{"blind_id": "todo", "package": "packages/todo"}],
                }),
                encoding="utf-8",
            )
            calls = 0

            def transient_then_success(args, judge_input, objective, prompt, output_dir):
                nonlocal calls
                calls += 1
                if calls == 1:
                    (output_dir / "agy_stderr.log").write_text(
                        'tls: failed to verify certificate: x509: certificate is valid for localhost',
                        encoding="utf-8",
                    )
                    return 1
                (output_dir / "agy_stderr.log").write_text("", encoding="utf-8")
                return 0

            with patch(
                "setup.llm_judge.pipeline.execute_prepared",
                side_effect=transient_then_success,
            ):
                result = run_campaign(
                    campaign_dir,
                    model="judge",
                    agy="agy",
                    timeout="1m",
                    effort=None,
                    limit=None,
                    repeat_pass=False,
                    repeat_fraction=0.1,
                    timeout_retries=2,
                    retry_delay=0,
                    cell_filters={},
                )
            self.assertEqual(calls, 2)
            self.assertEqual(result["completed"], 1)
            self.assertTrue((campaign_dir / "judgments/todo/attempt_001"
                             / "transient_retries/retry_001/agy_stderr.log").is_file())

    def test_dns_failure_is_transient(self):
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary)
            (output_dir / "agy_stderr.log").write_text(
                'There was a network issue connecting to the server, please try again. '
                'lookup daily-cloudcode-pa.googleapis.com on 127.0.0.53:53: server misbehaving',
                encoding="utf-8",
            )
            self.assertTrue(_transient_agy_error(output_dir))

    def test_temporary_model_catalog_failure_is_transient(self):
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary)
            (output_dir / "agy_stderr.log").write_text(
                'error: invalid model selection (--model "claude-opus-4-6-thinking"): '
                'model claude-opus-4-6-thinking is not recognized as a known model '
                'or custom model in settings',
                encoding="utf-8",
            )
            self.assertTrue(_transient_agy_error(output_dir))

    def test_benchmark_file_sink_is_removed_exactly_once(self):
        _install_vllm_wrapper_test_doubles()
        from aqa.benchmarks import benchmark as benchmark_module
        from aqa.benchmarks.bfs import BFS

        removed = []
        original_remove = benchmark_module.logger.remove
        benchmark_module.logger.remove = removed.append
        try:
            benchmark = object.__new__(BFS)
            benchmark._log_sink_id = 42
            benchmark.close()
            benchmark.close()
        finally:
            benchmark_module.logger.remove = original_remove

        self.assertEqual(removed, [42])

    def test_dfs_registry_exposes_stack_not_walk(self):
        state = TraversalState(
            current_node=0,
            visited={0},
            path_history=[0],
            adjacency={0: [1], 1: [0, 2], 2: [1]},
            algorithm="dfs",
        )
        state.update(1, state.adjacency)
        state.update(2, state.adjacency)
        state.update(1, state.adjacency)
        rendered = RegistryInjector().inject(state)
        self.assertIn("dfs_stack: [0, 1]", rendered)
        self.assertNotIn("0, 1, 2, 1", rendered)

    def test_ssv_uses_frozen_vi_id_and_full_sam_is_input_only(self):
        self.assertEqual(make_injector("vi").name, "vi")
        self.assertEqual(make_injector("full_sam").name, "vi")

    def test_ssv_corrects_missing_and_malformed_reports(self):
        state = TraversalState(
            current_node=0,
            visited={0},
            path_history=[0],
            adjacency={0: [1], 1: [0]},
            algorithm="bfs",
        )
        injector = make_injector("vi")
        injector.record_model_output(state, "I choose \\boxed{1}")
        missing_correction = injector.inject(state)
        self.assertIn("omitted the required [MY_STATE]", missing_correction)
        self.assertEqual(injector.verification_failure_count, 1)

        injector.record_model_output(
            state,
            "[MY_STATE]\ncurrent_node: zero\nvisited: [0]\n[/MY_STATE]\n\\boxed{1}",
        )
        malformed_correction = injector.inject(state)
        self.assertIn("malformed or incomplete", malformed_correction)
        self.assertEqual(injector.verification_failure_count, 2)

    def test_ssv_verifies_and_corrects_incorrect_reports_once(self):
        state = TraversalState(
            current_node=0,
            visited={0},
            path_history=[0],
            adjacency={0: [1], 1: [0]},
            algorithm="bfs",
        )
        injector = make_injector("vi")
        injector.record_model_output(
            state,
            "[MY_STATE]\ncurrent_node: 9\nvisited: [0, 9]\n[/MY_STATE]\n\\boxed{1}",
        )
        correction = injector.inject(state)
        self.assertEqual(correction.count("[CORRECTION]"), 1)
        self.assertEqual(injector.last_report_status, "incorrect")

        injector.record_model_output(
            state,
            "[MY_STATE]\ncurrent_node: 0\nvisited: [0]\n[/MY_STATE]\n\\boxed{1}",
        )
        self.assertNotIn("[CORRECTION]", injector.inject(state))
        self.assertEqual(injector.last_report_status, "verified")

    def test_judge_schema_requires_every_dimension(self):
        judgment = {
            "schema_version": JUDGE_SCHEMA_VERSION,
            "trajectory_id": "abc",
            "scores": {
                "state_tracking_quality": 3,
                "algorithmic_reasoning_action_coherence": 3,
                "history_feedback_use": 3,
                "visible_response_quality": 3,
            },
            "dominant_failure": "none",
            "first_reasoning_failure_turn": None,
            "evidence_turns": [0],
            "confidence": 0.8,
            "rationale": "The trace follows the available evidence.",
        }
        self.assertEqual(validate_judgment(judgment), [])

    def test_objective_metrics_count_rounds_failures_and_recovery(self):
        _install_vllm_wrapper_test_doubles()
        from aqa.benchmarks.bfs import BFS

        benchmark = BFS.__new__(BFS)
        benchmark._start_node = 0
        benchmark._graph = types.SimpleNamespace(nodes=[0, 1, 2])
        benchmark.max_step = 20
        benchmark._attempt_events = [
            {"outcome": "format_failure"},
            {"outcome": "valid_move"},
            {"outcome": "valid_move"},
        ]
        numeric, objective = benchmark._long_horizon_objective([1, 2], 1.0)
        self.assertEqual(numeric["completion"], 1)
        self.assertEqual(numeric["rounds"], 3)
        self.assertEqual(numeric["valid_moves"], 2)
        self.assertEqual(numeric["recoveries_after_error"], 1)
        self.assertEqual(objective["failure_type"], "none")

    def test_context_exhaustion_is_an_objective_failure(self):
        _install_vllm_wrapper_test_doubles()
        from aqa.benchmarks.bfs import BFS
        from aqa.utils import ContextLimitInvalid

        benchmark = BFS.__new__(BFS)
        benchmark._start_node = 0
        benchmark._graph = types.SimpleNamespace(nodes=[0, 1, 2])
        benchmark.max_step = 20
        benchmark._attempt_events = [{"outcome": "context_exhausted"}]
        numeric, objective = benchmark._long_horizon_objective(
            [ContextLimitInvalid("context full")], 0.0
        )
        self.assertEqual(numeric["context_exhaustions"], 1)
        self.assertEqual(numeric["failure_context_exhausted"], 1)
        self.assertEqual(objective["failure_type"], "context_exhausted")

    def test_aggregate_results_do_not_require_one_shared_graph(self):
        _install_vllm_wrapper_test_doubles()
        from aqa.benchmarks.bfs import BFS

        coordinator = BFS.__new__(BFS)
        coordinator.system_instruction = "Use BFS."
        metric, result = coordinator._pack_results(
            [{"metric": {"acc": 1.0}, "env": {"dataset_index": 7}}],
            teacher_forcing_mode=False,
        )
        self.assertEqual(metric["mean_acc"], 1.0)
        self.assertNotIn("nodes", result["env"])
        self.assertEqual(result["single_results"][0]["env"]["dataset_index"], 7)

    def test_clear_injection_keeps_verbatim_assistant_reply(self):
        _install_vllm_wrapper_test_doubles()
        from aqa.models.vllm_model import VLLMModel

        model = VLLMModel(model_id="test", enable_thinking=True)
        response = types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(
                content="Reasoning retained in visible reply. \\boxed{1}"))],
            usage=types.SimpleNamespace(model_dump=lambda: {"total_tokens": 7}),
        )
        with patch.object(model.client.chat.completions, "create", return_value=response):
            answer = model("[STATE] injected [/STATE]\n\nAdjacent nodes: [1].", history_prompt="Adjacent nodes: [1].")
        self.assertIn("\\boxed{1}", answer)
        self.assertEqual(model.history[0][0], "Adjacent nodes: [1].")
        self.assertEqual(model.history[0][1], "Reasoning retained in visible reply. \\boxed{1}")
        self.assertEqual(model.request_history[0]["actual_user_prompt"], "[STATE] injected [/STATE]\n\nAdjacent nodes: [1].")
        self.assertEqual(model.request_history[0]["retained_user_prompt"], "Adjacent nodes: [1].")

    def test_judge_package_removes_treatment_metadata_but_keeps_transcript(self):
        source = Path("/private/results/bfs/results_final.json")
        single_result = {
            "metric": {"acc": 1.0, "min_decov": 0.0},
            "env": {
                "instruction": "Use BFS.",
                "nodes": [0, 1],
                "edges": [[0, 1]],
                "start_node": 0,
                "injection_condition": "registry",
                "history_policy": "retain",
            },
            "output": {"answer_list": [1]},
            "history": {
                "model_history": [("[STATE] current_node: 0 [/STATE]\nAdjacent nodes: [1].", "I select \\boxed{1}")],
                "reasoning_history": ["I used the state block."],
                "request_history": [],
            },
        }
        package, objective = prepare_trajectory(
            source,
            0,
            result={"single_results": [single_result]},
            source_sha256="abc",
        )
        self.assertEqual(_find_forbidden(package), [])
        self.assertIn("[STATE]", package["turns"][0]["user_message_served"])
        self.assertIn("objective", objective)

    def test_segment_budget_is_global_across_bundle_cells(self):
        _install_vllm_wrapper_test_doubles()
        from experiment.runner import Experiment

        class FakeModelConfig:
            name = "fake"
            model_id = "fake"

            def build_vllm_model(self, thinking):
                return object()

            def get_run_config(self):
                return {}

        class FakeExperiment(Experiment):
            def __init__(self):
                super().__init__(FakeModelConfig(), num_instances=10)
                self.budgets = []

            def _run_single(self, **kwargs):
                budget = kwargs["stop_after_instances"]
                self.budgets.append(budget)
                return {"metric": {}, "full_result": {}, "processed": min(2, budget)}

        experiment = FakeExperiment()
        experiment.add_task("bfs", condition="raw", history_policy="retain")
        experiment.add_task("dfs", condition="raw", history_policy="retain")
        experiment.add_task("bfs", condition="registry", history_policy="retain")
        with tempfile.TemporaryDirectory() as directory:
            outcome = experiment.run(output_dir=directory, stop_after_instances=3)
        self.assertEqual(experiment.budgets, [3, 1])
        self.assertEqual(outcome["status"], "segment_complete")
        self.assertEqual(outcome["processed"], 3)

    def test_signal_checkpoint_without_instance_budget(self):
        _install_vllm_wrapper_test_doubles()
        from experiment.runner import Experiment

        class FakeModelConfig:
            name = model_id = "fake"
            def build_vllm_model(self, thinking):
                return object()

        experiment = Experiment(FakeModelConfig(), num_instances=200)
        experiment.add_task("bfs")
        with tempfile.TemporaryDirectory() as directory, patch.object(
            experiment, "_run_single", return_value={
                "incomplete": True, "completed": 32, "total": 200, "processed": 32,
            }
        ):
            outcome = experiment.run(output_dir=directory, stop_after_instances=None)
        self.assertEqual(outcome["status"], "segment_complete")
        self.assertEqual(outcome["processed"], 32)

    def test_concurrent_trajectories_preserve_order_and_close_workers(self):
        _install_vllm_wrapper_test_doubles()
        from aqa.benchmarks.benchmark import Benchmark, SegmentLimitReached

        closed = []

        class FakeModel:
            def close(self):
                closed.append(id(self))

        class FakeBenchmark(Benchmark):
            def __init__(self, output_dir=None, save_period=-1):
                super().__init__(
                    verbose=False, output_dir=output_dir, save_period=save_period
                )
                self.test_cases = list(range(6))

            @property
            def default_instruction(self):
                return "test"

            def pre_each_test(self, model, instruction=None, test_case=None, example_qa_lists=None):
                self.current = test_case

            def naive_test(self, model, *args):
                time.sleep((6 - self.current) * 0.002)
                metric = {"score": float(self.current)}
                return metric, {"metric": metric, "dataset_position": self.current}

            def _get_prompt(self):
                raise NotImplementedError

            def _extract_answer(self):
                raise NotImplementedError

            def calc_metric_tf(self):
                raise NotImplementedError

            def calc_metric_no_tf(self):
                raise NotImplementedError

            def _test_tf(self):
                raise NotImplementedError

            def _test_no_tf(self):
                raise NotImplementedError

        with tempfile.TemporaryDirectory() as directory:
            coordinator = FakeBenchmark(output_dir=directory, save_period=3)

            def worker_factory():
                return FakeBenchmark(), FakeModel()

            _, result = coordinator.test_with_examples_concurrent(
                worker_factory=worker_factory,
                max_workers=3,
                times=6,
            )

        self.assertEqual(
            [item["dataset_position"] for item in result["single_results"]],
            list(range(6)),
        )
        self.assertGreaterEqual(len(closed), 2)

        with tempfile.TemporaryDirectory() as directory:
            first_segment = FakeBenchmark(output_dir=directory, save_period=3)
            with self.assertRaises(SegmentLimitReached) as stopped:
                first_segment.test_with_examples_concurrent(
                    worker_factory=worker_factory,
                    max_workers=3,
                    times=6,
                    stop_after_instances=4,
                )
            self.assertEqual(stopped.exception.completed, 4)

            resumed = FakeBenchmark(output_dir=directory, save_period=3)
            _, resumed_result = resumed.test_with_examples_concurrent(
                worker_factory=worker_factory,
                max_workers=3,
                times=6,
                resume=True,
            )
            self.assertEqual(
                [item["dataset_position"] for item in resumed_result["single_results"]],
                list(range(6)),
            )
