import abc
import concurrent.futures
import json
import os
import os.path as osp
import pickle as pkl
import tempfile
import threading

from loguru import logger

from aqa.utils import DialogLogger, dict_mean, InvalidEncoder, setup_logger


_CHECKPOINT_REQUESTED = False


def request_checkpoint() -> None:
    """Request a clean stop after the currently executing graph instance."""
    global _CHECKPOINT_REQUESTED
    _CHECKPOINT_REQUESTED = True


def clear_checkpoint_request() -> None:
    global _CHECKPOINT_REQUESTED
    _CHECKPOINT_REQUESTED = False


def checkpoint_requested() -> bool:
    return _CHECKPOINT_REQUESTED


def _dataset_index(test_case, fallback):
    if isinstance(test_case, dict):
        return test_case.get("_dataset_index", fallback)
    return fallback


class SegmentLimitReached(RuntimeError):
    """A resumable evaluation segment reached its configured instance budget."""

    def __init__(self, completed: int, total: int, processed: int):
        self.completed = completed
        self.total = total
        self.processed = processed
        super().__init__(
            f"Segment processed {processed} instances and is at {completed}/{total} cumulative"
        )


class Benchmark(metaclass=abc.ABCMeta):
    def __init__(
            self, format_tolerant=True, max_retry=0, max_step=None,
            verbose=True, output_dir=None, save_period=-1
    ):
        self.format_tolerant = format_tolerant
        # `max_retry` and `max_step` are only activated when not teacher forcing
        self.max_retry = max_retry
        # `max_step` will be deactivated if `max_step is None`
        self.max_step = max_step

        self.teacher = None
        self.dialog_logger = DialogLogger(order=["System", "Q", "A", "T"], enabled=verbose)
        self.test_cases = []
        self.output_dir = output_dir
        self._log_sink_id = setup_logger(output=output_dir)

        # `self.save_period > 0`: save every `self.save_period` test cases
        # `self.save_period == 0`: only save the final result
        # `self.save_period < 0`: dont save results at all
        self.save_period = save_period
        assert self.save_period < 0 or self.output_dir is not None

        # Whether the model is running in thinking mode.
        # Auto-detected from the model in `test_with_examples()`.
        # Subclass `default_instruction` properties use this to adapt:
        #   - thinking=True  → "Think step-by-step..." (verbose CoT)
        #   - thinking=False → concise "Reply with only the number" directives
        self._thinking_mode = False

    def load_testcases_from_file(self, path):
        logger.info(f"loading testcases from {path}")
        with open(path, encoding="utf-8") as handle:
            self.test_cases = json.load(handle)
        assert isinstance(self.test_cases, list), self.test_cases

    def close(self):
        """Release the cell-specific Loguru sink owned by this benchmark."""
        if self._log_sink_id is not None:
            logger.remove(self._log_sink_id)
            self._log_sink_id = None

    def reset(self, test_case):
        self.test_case = test_case
        self.teacher.reset()
        self._teacher_qa_list = []

    def reset_model(self, model, instruction=None, example_qa_lists=None, verbose=True):
        # clear dialog history and give instruction
        # will use `self.default_instruction` if `instruction` is None
        if instruction is None:
            instruction = self.default_instruction

        model.reset(instruction)
        if verbose:
            self.dialog_logger.info(System=instruction)

        if example_qa_lists is not None:
            example_qa_lists = self._preprocess_examples(example_qa_lists)
            model.add_history(example_qa_lists)
            if verbose:
                for qa_list in example_qa_lists:
                    for q, a in qa_list:
                        self.dialog_logger.info(Q=q)
                        self.dialog_logger.info(A=a)

    def _preprocess_examples(self, qa_lists):
        example_qa_lists = []
        for qa_list in qa_lists:
            example_qa_list = [(q, str(a) if a is not None else "") for q, a in qa_list]
            example_qa_lists.append(example_qa_list)

        return example_qa_lists

    def pre_each_test(self, model, instruction=None, test_case=None, example_qa_lists=None):
        self.reset(test_case)
        self._current_model = model
        # will use `self.default_instruction` if `instruction` is None
        self.reset_model(model, instruction, example_qa_lists)

    def _refresh_teacher_qa(self):
        # teacher always recieve a fresh initial prompt without previous context
        self.reset_model(self.teacher, verbose=False)
        self._teacher_qa_list = []

    def _get_result(
        self, metric, answer_list, teacher_answer_list,
        model_history, teacher_forcing, instruction=None
    ):
        reasoning_hist = getattr(self._current_model, "reasoning_history", []) if hasattr(self, "_current_model") else []
        request_hist = getattr(self._current_model, "request_history", []) if hasattr(self, "_current_model") else []
        result = {}
        result["metric"] = metric
        result["output"] = dict(
            answer_list=answer_list,
            teacher_answer_list=teacher_answer_list
        )
        result["env"] = dict(
            teacher_forcing=teacher_forcing,
            instruction=self.default_instruction if instruction is None else instruction
        )
        result["history"] = dict(
            model_history=model_history,
            reasoning_history=list(reasoning_hist),
            request_history=list(request_hist),
            teacher_history=self._teacher_qa_list
        )

        return result

    def _pack_results(self, single_results, teacher_forcing_mode):
        # summarize the metrics from each test run and pack the detailed results
        metrics = [result["metric"] for result in single_results]
        metric = dict_mean(metrics)

        metric = {"mean_" + k: v for k, v in metric.items()}

        full_result = {}
        full_result["metric"] = metric
        full_result["env"] = dict(
            times=len(metrics),
            teacher_forcing_mode=teacher_forcing_mode,
            default_instruction=self.default_instruction
        )
        full_result["single_results"] = single_results

        return metric, full_result

    # TODO: Deprecated
    def _independent_test(self, model, times, teacher_forcing_mode):
        teacher_forcing = teacher_forcing_mode == "l1"

        metrics = []
        single_results = []
        for i in range(times):
            metric, single_result = self.naive_test(model, teacher_forcing)

            logger.info(f"Evaluation metric #{i}: {metric}")
            metrics.append(metric)
            single_results.append(single_result)

        return self._pack_results(metrics, single_results, teacher_forcing_mode)

    # TODO: Deprecated
    def _context_kept_test(self, model, times, teacher_forcing_mode):
        # model's history will be cleared before each run
        # teacher model's history will be used as example in the intruction prompt
        # at the beginning of each run

        def get_tf_flag(i):
            # i: current run is the `i`-th run. `i` in [0, `times` - 1]
            if teacher_forcing_mode == "l2":
                return False

            if teacher_forcing_mode == "l4":
                return True

            return i < times - 1

        instruction_w_examples = self.default_instruction \
            + "\nHere are some examples (the right answer for each example is different):\n"

        metrics = []
        single_results = []
        for i in range(times):
            metric, single_result = self.naive_test(
                model, get_tf_flag(i),
                instruction=None if i == 0 else instruction_w_examples
            )

            logger.info(f"Evaluation metric #{i}: {metric}")

            if not get_tf_flag(i):
                self._refresh_teacher_qa()
                single_result["history"]["teacher_history"] = self._teacher_qa_list

            metrics.append(metric)
            single_results.append(single_result)

            example_ctx = f"Example #{i + 1}: \n" + model.rebuild_context(self._teacher_qa_list)
            instruction_w_examples += example_ctx

        return self._pack_results(metrics, single_results, teacher_forcing_mode)

    # TODO: Deprecated
    def test_multi_time(self, model, times, teacher_forcing_mode="l0"):
        # teacher forcing options:
        # "l0": no teacher forcing, context is cleared after each test
        # "l1": naive teacher forcing, context is cleared after each test
        # "l2": no teacher forcing during the current test, previous context is used as
        #       initial prompt after forced
        # "l3": similar to "l4" but the final test runs in the "l2" mode
        # "l4": full teacher forcing, previous context is used as initial prompt after forced

        assert teacher_forcing_mode in ["l0", "l1", "l2", "l3", "l4"], teacher_forcing_mode

        if teacher_forcing_mode in ["l0", "l1"]:
            return self._independent_test(model, times, teacher_forcing_mode)

        return self._context_kept_test(model, times, teacher_forcing_mode)

    def _add_examples(self, instruction, qa_lists, rebuild_context_func):
        if not qa_lists:
            return instruction

        instruction_w_examples = instruction \
            + "\nHere are some examples (the right answer for each example is different):\n"

        for i, qa_list in enumerate(qa_lists):
            example_ctx = f"Example #{i + 1}: \n" + rebuild_context_func(qa_list)
            instruction_w_examples += example_ctx

        return instruction_w_examples

    def _init_teacher_qa_lists(self, num_examples):
        if not num_examples:
            return []

        teacher_qa_lists = []
        for example_case in self.test_cases[- num_examples:]:
            self.reset(example_case)
            self._refresh_teacher_qa()
            teacher_qa_lists.append(self._teacher_qa_list)

        return teacher_qa_lists

    def _if_ckpt_exist(self):
        return osp.exists(osp.join(self.output_dir, "last_checkpoint"))

    def _atomic_write(self, path, write_func):
        """Write one file atomically in its destination directory."""
        directory = osp.dirname(path)
        os.makedirs(directory, exist_ok=True)
        fd, temporary_path = tempfile.mkstemp(prefix=".tmp-", dir=directory)
        try:
            with os.fdopen(fd, "wb") as handle:
                write_func(handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, path)
        except Exception:
            try:
                os.unlink(temporary_path)
            except FileNotFoundError:
                pass
            raise

    def _atomic_json_dump(self, payload, path):
        self._atomic_write(
            path,
            lambda handle: handle.write(
                json.dumps(payload, cls=InvalidEncoder).encode("utf-8")
            ),
        )

    def _save_ckpt(self, ckpt, filename):
        # Avoid retaining one ever-growing pickle per evaluated graph. One
        # atomically replaced intermediate checkpoint is enough to resume;
        # the final checkpoint remains separately named for provenance.
        target_name = filename if filename == "results_final.pkl" else "checkpoint.pkl"
        target_path = osp.join(self.output_dir, target_name)
        logger.info("Saving ckpt to {}".format(target_path))

        self._atomic_write(target_path, lambda handle: pkl.dump(ckpt, handle))
        self._atomic_write(
            osp.join(self.output_dir, "last_checkpoint"),
            lambda handle: handle.write(target_name.encode("utf-8")),
        )

    def _load_ckpt(self):
        with open(osp.join(self.output_dir, "last_checkpoint"), mode="r") as f:
            filename = f.readline()

        logger.info("Loading ckpt from {}".format(osp.join(self.output_dir, filename)))

        with open(osp.join(self.output_dir, filename), mode="rb") as handle:
            ckpt = pkl.load(handle)
        # TODO: if the evaluation is finished, there will be no need for `teacher_qa_lists`
        if filename == "results_final.pkl":
            # A job can be interrupted after the final checkpoint but before
            # the final JSON summary. Resume from the saved list rather than
            # treating the result mapping itself as a sequence of instances.
            return ckpt["single_results"], []

        return ckpt["single_results"], ckpt["teacher_qa_lists"]

    def test_with_examples(
        self,
        model,
        times,
        num_examples=0,
        teacher_forcing=False,
        weak_tg_chances=0,
        resume=False,
        stop_after_instances=None,
    ):
        # Auto-detect thinking mode from the model BEFORE any
        # self.default_instruction access, so subclass instructions adapt.
        self._thinking_mode = getattr(
            model, "chat_template_kwargs", {}
        ).get("enable_thinking", False)

        assert times <= len(self.test_cases), self.test_cases
        assert num_examples <= len(self.test_cases), self.test_cases

        if resume and self._if_ckpt_exist():
            single_results, teacher_qa_lists = self._load_ckpt()
            logger.info(f"Resume at #{len(single_results)}")
        else:
            single_results = []
            teacher_qa_lists = self._init_teacher_qa_lists(num_examples)

        start = len(single_results)
        if stop_after_instances is not None and stop_after_instances <= 0:
            raise ValueError("stop_after_instances must be positive when set")
        stop = times
        if stop_after_instances is not None:
            stop = min(times, start + stop_after_instances)

        for i, test_case in enumerate(self.test_cases[start: stop]):
            i += start + 1

            dataset_index = _dataset_index(test_case, i - 1)
            logger.info(
                f"[concurrency=1] Starting problem {i}/{times} "
                f"(dataset_index={dataset_index})"
            )

            self.pre_each_test(
                model,
                instruction=self.default_instruction,
                test_case=test_case,
                example_qa_lists=teacher_qa_lists
            )

            metric, single_result = self.naive_test(
                model, teacher_forcing, weak_tg_chances, self.default_instruction
            )
            logger.info(
                f"[concurrency=1] Completed problem {i}/{times} "
                f"(dataset_index={dataset_index}) metric={metric}"
            )

            if num_examples:
                teacher_qa_lists = teacher_qa_lists[1:]
                if not teacher_forcing:
                    self._refresh_teacher_qa()
                    # single_result["history"]["teacher_history"] = deepcopy(self._teacher_qa_list)
                teacher_qa_lists.append(self._teacher_qa_list)

            single_results.append(single_result)

            if self.save_period > 0 and not i % self.save_period:
                self._save_ckpt(
                    {"single_results": single_results, "teacher_qa_lists": teacher_qa_lists},
                    "checkpoint.pkl",
                )
                # Also save incremental JSON for human-readable progress
                interim_metric, interim_result = self._pack_results(
                    single_results, teacher_forcing_mode=teacher_forcing
                )
                self._atomic_json_dump(
                    interim_result,
                    osp.join(self.output_dir, "results_interim.json"),
                )
                logger.info(f"Checkpoint saved: {i}/{times} instances complete")

            if checkpoint_requested():
                if self.save_period >= 0:
                    self._save_ckpt(
                        {"single_results": single_results, "teacher_qa_lists": teacher_qa_lists},
                        "checkpoint.pkl",
                    )
                raise SegmentLimitReached(
                    completed=len(single_results),
                    total=times,
                    processed=len(single_results) - start,
                )

        if stop < times:
            # A segment can end between regular checkpoint intervals. Make the
            # exact resumable state durable before returning control to Slurm.
            if self.save_period >= 0:
                self._save_ckpt(
                    {"single_results": single_results, "teacher_qa_lists": teacher_qa_lists},
                    "checkpoint.pkl",
                )
            raise SegmentLimitReached(
                completed=len(single_results),
                total=times,
                processed=len(single_results) - start,
            )

        metric, full_result = self._pack_results(
            single_results, teacher_forcing_mode=teacher_forcing
        )

        if self.save_period >= 0:
            self._save_ckpt(full_result, "results_final.pkl")

            logger.info("Saving json to {}".format(osp.join(self.output_dir, "results_final.json")))
            self._atomic_json_dump(
                full_result,
                osp.join(self.output_dir, "results_final.json"),
            )

        logger.info(f"Final metrics: {metric}")

        return metric, full_result

    def test_with_examples_concurrent(
        self,
        worker_factory,
        max_workers,
        times,
        num_examples=0,
        teacher_forcing=False,
        weak_tg_chances=0,
        resume=False,
        stop_after_instances=None,
        thinking=False,
    ):
        """Evaluate independent graph trajectories in concurrent waves.

        Each worker owns an isolated benchmark and model session. Only this
        coordinator appends results and writes checkpoints, preserving dataset
        order and prefix-based resume semantics.
        """
        if max_workers <= 0:
            raise ValueError("max_workers must be positive")
        if num_examples:
            raise ValueError("concurrent evaluation does not support cross-instance examples")
        if teacher_forcing:
            raise ValueError("concurrent evaluation requires independent trajectories")
        if stop_after_instances is not None and stop_after_instances <= 0:
            raise ValueError("stop_after_instances must be positive when set")
        assert times <= len(self.test_cases), self.test_cases

        self._thinking_mode = thinking
        if resume and self._if_ckpt_exist():
            single_results, teacher_qa_lists = self._load_ckpt()
            logger.info(f"Resume at #{len(single_results)}")
        else:
            single_results = []
            teacher_qa_lists = []

        start = len(single_results)
        stop = times
        if stop_after_instances is not None:
            stop = min(times, start + stop_after_instances)

        thread_state = threading.local()
        resources = []
        resources_lock = threading.Lock()

        def run_one(position):
            if not hasattr(thread_state, "worker"):
                worker_benchmark, worker_model = worker_factory()
                worker_benchmark._thinking_mode = thinking
                thread_state.worker = (worker_benchmark, worker_model)
                with resources_lock:
                    resources.append(thread_state.worker)
            worker_benchmark, worker_model = thread_state.worker
            instruction = worker_benchmark.default_instruction
            worker_benchmark.pre_each_test(
                worker_model,
                instruction=instruction,
                test_case=worker_benchmark.test_cases[position],
                example_qa_lists=[],
            )
            _, single_result = worker_benchmark.naive_test(
                worker_model,
                teacher_forcing,
                weak_tg_chances,
                instruction,
            )
            return position, single_result

        last_saved = start
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                for wave_start in range(start, stop, max_workers):
                    wave_positions = list(
                        range(wave_start, min(stop, wave_start + max_workers))
                    )
                    wave_concurrency = len(wave_positions)
                    dataset_indices = [
                        _dataset_index(self.test_cases[position], position)
                        for position in wave_positions
                    ]
                    logger.info(
                        f"[concurrency={wave_concurrency}] Starting problems "
                        f"{wave_positions[0] + 1}-{wave_positions[-1] + 1}/{times} "
                        f"(dataset_indices={dataset_indices})"
                    )
                    futures = [executor.submit(run_one, position) for position in wave_positions]
                    wave_results = [future.result() for future in futures]
                    returned_positions = [position for position, _ in wave_results]
                    if returned_positions != wave_positions:
                        raise RuntimeError("Concurrent worker results lost deterministic order")
                    single_results.extend(result for _, result in wave_results)
                    for position, result in wave_results:
                        dataset_index = _dataset_index(
                            self.test_cases[position], position
                        )
                        logger.info(
                            f"[concurrency={wave_concurrency}] Completed problem "
                            f"{position + 1}/{times} (dataset_index={dataset_index}) "
                            f"metric={result['metric']}"
                        )

                    should_save = (
                        self.save_period > 0
                        and len(single_results) - last_saved >= self.save_period
                    )
                    if should_save or checkpoint_requested():
                        self._save_ckpt(
                            {
                                "single_results": single_results,
                                "teacher_qa_lists": teacher_qa_lists,
                            },
                            "checkpoint.pkl",
                        )
                        _, interim_result = self._pack_results(
                            single_results, teacher_forcing_mode=teacher_forcing
                        )
                        self._atomic_json_dump(
                            interim_result,
                            osp.join(self.output_dir, "results_interim.json"),
                        )
                        last_saved = len(single_results)
                        logger.info(
                            f"Concurrent checkpoint saved: {len(single_results)}/{times} "
                            "instances complete"
                        )

                    if checkpoint_requested():
                        raise SegmentLimitReached(
                            completed=len(single_results),
                            total=times,
                            processed=len(single_results) - start,
                        )
        finally:
            for worker_benchmark, worker_model in resources:
                for resource, label in (
                    (worker_benchmark, "trajectory benchmark"),
                    (worker_model, "trajectory model client"),
                ):
                    close = getattr(resource, "close", None)
                    if not callable(close):
                        continue
                    try:
                        close()
                    except Exception as error:
                        logger.warning(f"Failed to close {label}: {error}")

        if stop < times:
            if self.save_period >= 0 and len(single_results) != last_saved:
                self._save_ckpt(
                    {"single_results": single_results, "teacher_qa_lists": teacher_qa_lists},
                    "checkpoint.pkl",
                )
            raise SegmentLimitReached(
                completed=len(single_results),
                total=times,
                processed=len(single_results) - start,
            )

        metric, full_result = self._pack_results(
            single_results, teacher_forcing_mode=teacher_forcing
        )
        if self.save_period >= 0:
            self._save_ckpt(full_result, "results_final.pkl")
            logger.info("Saving json to {}".format(osp.join(self.output_dir, "results_final.json")))
            self._atomic_json_dump(
                full_result,
                osp.join(self.output_dir, "results_final.json"),
            )
        logger.info(f"Final metrics: {metric}")
        return metric, full_result

    @property
    @abc.abstractmethod
    def default_instruction(self):
        pass

    @abc.abstractmethod
    def _get_prompt(self):
        pass

    @abc.abstractmethod
    def _extract_answer(self):
        """
            return extracted answer with the correct format after checking for
            errors such as invalid format or value.
            return `Invalid` accordingly if erros are found.
        """
        pass

    @abc.abstractmethod
    def calc_metric_tf(self, answer_list, target_list):
        pass

    @abc.abstractmethod
    def calc_metric_no_tf(self, answer_list, target_list):
        pass

    @abc.abstractmethod
    def _test_no_tf(self, model, weak_tg_chances=0):
        pass

    @abc.abstractmethod
    def _test_tf(self, model):
        pass

    @abc.abstractmethod
    def naive_test(self, model, teacher_forcing=False, weak_tg_chances=0, instruction=None):
        pass
