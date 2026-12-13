import networkx
import re

from loguru import logger

from aqa.utils import ContextLimitInvalid, Invalid, FormatInvalid, ValueInvalid
from aqa.state_injection import TraversalState, make_injector, RawInjector

from .benchmark import Benchmark


# TODO: refine or just remove provide_state
class TraverseGraph(Benchmark):
    def __init__(
        self, node_num=4, explain_algo=True, mcq=False, provide_state=False,
        format_tolerant=True, max_retry=0, max_step=None,
        verbose=True, output_dir=None, save_period=-1,
        injector=None, history_policy="retain", preserve_assistant_response=True,
        system_instruction=None,
        retry_observation_policy="legacy_feedback_only",
    ):
        super(TraverseGraph, self).__init__(
            format_tolerant, max_retry, max_step, verbose, output_dir, save_period
        )
        self.node_num = node_num
        self.explain_algo = explain_algo
        self.mcq = mcq
        self.provide_state = provide_state
        self.injector = injector or RawInjector()
        if history_policy not in {"retain", "clear_injection", "memory_only", "no_history"}:
            raise ValueError(
                "history_policy must be retain, clear_injection, memory_only, or no_history, "
                f"got {history_policy!r}"
            )
        self.history_policy = history_policy
        self.preserve_assistant_response = preserve_assistant_response
        self.system_instruction = system_instruction
        if retry_observation_policy not in {"legacy_feedback_only", "current_observation_v1"}:
            raise ValueError(f"Unknown retry observation policy: {retry_observation_policy!r}")
        self.retry_observation_policy = retry_observation_policy

        # Guard: design doc Section 7.3 — never combine provide_state with injector
        if self.injector.name != "raw" and self.provide_state:
            logger.warning(
                "Forcing provide_state=False because an external state "
                "injector is active (condition=%s).", self.injector.name
            )
            self.provide_state = False

        # Set `self.teacher` here

    def reset(self, test_case=None):
        super(TraverseGraph, self).reset(test_case)
        self._dataset_index = None
        self._last_objective = None

        # TODO: maybe choose random node as the starting node
        self._start_node = 0

        if test_case is None:
            logger.info("Generating random graph.")
            self._graph = networkx.random_tree(self.node_num).to_undirected()
        else:
            logger.info("Using pre-generated random graph.")
            self._dataset_index = test_case.get("_dataset_index")
            self._graph = networkx.Graph()
            assert len(test_case["nodes"]) == self.node_num, test_case["nodes"]
            self._graph.add_nodes_from(test_case["nodes"])
            self._graph.add_edges_from(test_case["edges"])

    def _get_adj_nodes(self, curr_node):
        return [n for _, n in self._graph.edges(curr_node)]

    def _get_graph_adjacency(self):
        """Build adjacency dict from networkx graph for TraversalState."""
        adj = {}
        for node in self._graph.nodes:
            adj[node] = sorted(n for _, n in self._graph.edges(node))
        return adj

    def _get_valid_nodes(self, next_node, visited_nodes):
        raise NotImplementedError

    def _get_prompt(self, next_node, visited_nodes):
        '''
        Generate prompt used in exploration step

        Return: prompt (string)
        '''

        if len(set(visited_nodes + [next_node])) == len(self._graph.nodes):
            return "Well Done. You have visited all the nodes in the graph. " \
                   "Total number of steps: {}".format(len(visited_nodes[1:] + [next_node]))

        adj_nodes = self._get_adj_nodes(next_node)

        prompt = "Adjacent nodes: [{}].".format(", ".join([str(i) for i in adj_nodes]))

        if self.provide_state:
            unvisited_adj_nodes = set(adj_nodes).difference(set(visited_nodes))
            if len(unvisited_adj_nodes) == 0:
                prompt += " You have visited all nodes adjacent to this node."
            else:
                prompt += " You have not visited node {}." \
                          .format(", ".join([str(i) for i in unvisited_adj_nodes]))
        if self.mcq:
            valid_nodes = self._get_valid_nodes(next_node, visited_nodes)
            valid_nodes = [str(node) for node in valid_nodes]

            prompt += " Valid nodes: {}.".format(", ".join(valid_nodes))

        return prompt

    def _get_prompt_when_invalid(self, valid_nodes):
        raise NotImplementedError

    def _get_prompt_when_weak_tg(self, valid_nodes):
        raise NotImplementedError

    def _refresh_teacher_qa(self):
        super(TraverseGraph, self)._refresh_teacher_qa()

        response = ""
        prompt = self._get_prompt(self._start_node, [])
        decov_sum = 0.0  # ignore the starting node

        next_node = self._start_node
        node_history = [self._start_node]

        # while exist node not visited
        while len(set(self._graph.nodes).difference(set(node_history))) != 0:
            response = self.teacher(prompt)
            next_node = int(response)

            self._teacher_qa_list.append((prompt, next_node))
            prompt = self._get_prompt(next_node, node_history)

            decov_sum += self._calc_decoverage(node_history + [next_node])
            node_history.append(next_node)

        self._teacher_qa_list.append((prompt, None))

        # remove start node in node_history
        node_history = node_history[1:]

        return decov_sum

    def _extract_answer(self, reply, valid_nodes):
        # parse reply from model and return the formatted answer
        # return an `Invalid` if failed to do so

        # 1. Try \boxed{} first (handles both single and double braces)
        boxed = re.findall(r'\\boxed\{{1,2}([\d,]+)\}{1,2}', reply)
        if boxed:
            next_node = int(boxed[-1].replace(',', ''))
            if next_node not in valid_nodes:
                return ValueInvalid(next_node)
            return next_node

        # Format-tolerant digit scraping removed: extracting arbitrary numbers
        # from verbose reasoning text produces garbage node selections.
        # If the model didn't produce \boxed{}, it's a format failure.

        try:
            next_node = int(reply)

            if next_node not in valid_nodes:
                return ValueInvalid(next_node)
            return next_node
        except ValueError:
            return FormatInvalid(reply)

    def _init_stack_or_queue(self):
        raise NotImplementedError

    def _update_stack_or_queue(self, next_node, stack_or_queue, node_history):
        raise NotImplementedError

    def _check_algo(self, next_node, stack_or_queue, visited_nodes):
        '''
        Check whether `next_node` follows the traversing algorithm (BFS/DFS)
        Will assume the previous steps in `node_history` already follow the traversing algorithm

        Return
        - boolean: if selected interface follows dfs
        '''
        raise NotImplementedError

    def _calc_decoverage(self, visited_nodes):
        assert self._start_node in visited_nodes
        return 1 - len(set(visited_nodes)) / len(self._graph.nodes)

    def calc_metric_no_tf(self, node_history):
        assert len(node_history) > 0

        decov_list = [self._calc_decoverage([self._start_node])]
        highest_cnt = 0
        is_following_algo = True

        stack_or_queue = self._init_stack_or_queue()

        for idx, node in enumerate(node_history):
            if isinstance(node, Invalid):
                assert idx == len(node_history) - 1, \
                    f"Only the last node can be Invalid without teacher forcing. {node_history}"
                break

            # `is_following_algo` will remain `True` until `model` stops following bfs
            if is_following_algo:
                is_following_algo = self._check_algo(
                    node, stack_or_queue, [self._start_node] + node_history[:idx]
                )
            if is_following_algo:
                highest_cnt = idx + 1
                stack_or_queue = self._update_stack_or_queue(
                    node, stack_or_queue, [self._start_node] + node_history[:idx]
                )

            decov = self._calc_decoverage([self._start_node] + node_history[:idx + 1])
            assert decov <= decov_list[-1], "`decov_list` should be a non-ascent sequence"
            decov_list.append(decov)

        # ignore the starting node
        # dont ignore last invalid
        acc = highest_cnt / len(node_history)
        min_decov = decov_list[-1]
        # ignore the starting node
        decov_list = decov_list[1:]
        sum_decov = sum(decov_list)

        metric = {
            "acc": acc,
            "min_decov": min_decov,
            "sum_decov": sum_decov,
            # "decov_list": decov_list
        }
        return metric

    def calc_metric_tf(self, node_history, teacher_node_history):
        assert len(node_history) > 0

        decov_list = [self._calc_decoverage([self._start_node])]
        cnt = 0

        stack_or_queue = self._init_stack_or_queue()

        for idx, (node, teacher_node) in enumerate(
            zip(node_history, teacher_node_history)
        ):
            is_following_algo = self._check_algo(
                node, stack_or_queue, [self._start_node] + teacher_node_history[:idx]
            )

            if is_following_algo:
                cnt += 1

            stack_or_queue = self._update_stack_or_queue(
                teacher_node, stack_or_queue, [self._start_node] + teacher_node_history[:idx]
            )

            if isinstance(node, Invalid):
                decov = decov_list[-1]
            else:
                decov = self._calc_decoverage(
                    [self._start_node] + teacher_node_history[:idx] + [node]
                )
            assert decov <= decov_list[-1], "`decov_list` should be a non-ascent sequence"
            decov_list.append(decov)

        # ignore the starting node
        # dont ignore last invalid
        acc = cnt / len(node_history)
        min_decov = decov_list[-1]
        # ignore the starting node
        decov_list = decov_list[1:]
        sum_decov = sum(decov_list)

        metric = {
            "acc": acc,
            "min_decov": min_decov,
            "sum_decov": sum_decov,
            # "decov_list": decov_list
        }
        return metric

    def _long_horizon_objective(self, node_history, algorithm_accuracy):
        """Build deterministic reliability outcomes from the recorded attempts."""
        events = list(getattr(self, "_attempt_events", []))
        valid_moves = sum(event["outcome"] == "valid_move" for event in events)
        format_failures = sum(event["outcome"] == "format_failure" for event in events)
        invalid_actions = sum(event["outcome"] == "invalid_action" for event in events)
        context_exhaustions = sum(event["outcome"] == "context_exhausted" for event in events)
        rounds = len(events)
        error_streaks = sum(
            event["outcome"] != "valid_move"
            and (index == 0 or events[index - 1]["outcome"] == "valid_move")
            for index, event in enumerate(events)
        )
        recoveries = sum(
            event["outcome"] == "valid_move"
            and index > 0
            and events[index - 1]["outcome"] != "valid_move"
            for index, event in enumerate(events)
        )
        visited_nodes = {self._start_node}
        visited_nodes.update(node for node in node_history if not isinstance(node, Invalid))
        completed = len(visited_nodes) == len(self._graph.nodes)

        if completed and algorithm_accuracy == 1.0:
            failure_type = "none"
        elif events and events[-1]["outcome"] == "context_exhausted":
            failure_type = "context_exhausted"
        elif events and events[-1]["outcome"] == "format_failure":
            failure_type = "format_failure"
        elif events and events[-1]["outcome"] == "invalid_action":
            failure_type = "invalid_action"
        elif algorithm_accuracy < 1.0:
            failure_type = "algorithm_deviation"
        elif self.max_step is not None and valid_moves >= self.max_step:
            failure_type = "max_steps"
        else:
            failure_type = "incomplete_traversal"

        numeric = {
            "completion": int(completed),
            "valid_moves": valid_moves,
            "valid_move_rate": valid_moves / rounds if rounds else 0.0,
            "traversal_correctness": algorithm_accuracy,
            "rounds": rounds,
            "format_failures": format_failures,
            "invalid_action_attempts": invalid_actions,
            "context_exhaustions": context_exhaustions,
            "error_streaks": error_streaks,
            "recoveries_after_error": recoveries,
            "recovery_rate": recoveries / error_streaks if error_streaks else 0.0,
            "failure_none": int(failure_type == "none"),
            "failure_format": int(failure_type == "format_failure"),
            "failure_invalid_action": int(failure_type == "invalid_action"),
            "failure_algorithm_deviation": int(failure_type == "algorithm_deviation"),
            "failure_max_steps": int(failure_type == "max_steps"),
            "failure_incomplete": int(failure_type == "incomplete_traversal"),
            "failure_context_exhausted": int(failure_type == "context_exhausted"),
        }
        return numeric, {
            **numeric,
            "completed": completed,
            "failure_type": failure_type,
            "attempts": events,
        }

    def _test_no_tf(self, model, weak_tg_chances=0):
        '''
        Return:
        - accuracy: percentage of node selected following the traversing algorithm (BFS/DFS)
        - decov_list: list of (1 - coverages)
        - trace of node explored by model
        '''
        # Detect algorithm from class name for state injection
        algo = "dfs" if "DFS" in self.__class__.__name__ or "Dfs" in self.__class__.__name__ else "bfs"

        # Initialize ground-truth traversal state
        graph_adj = self._get_graph_adjacency()
        traversal_state = TraversalState(
            current_node=self._start_node,
            visited={self._start_node},
            path_history=[self._start_node],
            adjacency=graph_adj,
            algorithm=algo,
        )
        self._attempt_events = []
        model_memory = getattr(model, "model_memory", None)
        if self.history_policy == "memory_only" and not model_memory:
            raise ValueError("memory_only requires a model-managed memory wrapper")
        if model_memory:
            expected_history = "retain" if model_memory["mode"] == "injection" else "memory_only"
            if self.history_policy != expected_history or self.injector.name != "raw":
                raise ValueError("Model memory requires matching history and no harness state injection")

        # Reset SSV correction counter if applicable.
        if hasattr(self.injector, 'reset_corrections'):
            self.injector.reset_corrections()

        prompt = self._get_prompt(self._start_node, [])

        # SSV: instruct the model to output [MY_STATE] for verification.
        # This instruction is ONLY added for Condition 4 — other conditions
        # must NOT ask the model to produce state tags (design doc §6.4).
        if self.injector.name == "vi":
            prompt += (
                "\nAfter reasoning, state your current understanding of the graph "
                "traversal state using the following format before your final answer:\n"
                "[MY_STATE]\n"
                "current_node: <node>\n"
                "visited: [<comma-separated nodes>]\n"
                "[/MY_STATE]\n"
                "Then provide your next move within \\boxed{}."
            )

        node_history = []

        retry_cnt = 0
        # for weak tg
        weak_tg_cnt = 0
        do_algo_check = weak_tg_chances > 0
        stack_or_queue = self._init_stack_or_queue()

        valid_nodes = self._get_valid_nodes(self._start_node, [])

        while (
            len(set([self._start_node] + node_history)) != len(self._graph.nodes)
            and (self.max_step is None or len(node_history) < self.max_step)
            and retry_cnt < (self.max_retry + 1)
        ):
            # Apply state injection dynamically — ensures retry/invalid
            # prompts also receive injection (Bug 2 fix)
            injection = self.injector.inject(traversal_state)
            full_prompt = f"{injection}\n\n{prompt}" if injection else prompt
            if model_memory:
                # Only current observation/action feedback, never visited/frontier truth.
                feedback = "Start of problem."
                if self._attempt_events:
                    last = self._attempt_events[-1]
                    feedback = f"Previous action: {last['selected_node']}; outcome: {last['outcome']}."
                observation = self._get_prompt(traversal_state.current_node, [self._start_node] + node_history)
                full_prompt = f"Current node: {traversal_state.current_node}. {feedback}\n{observation}"
            # The clear policy removes only the harness injection from the
            # *future* transcript.  The environment prompt and the exact
            # assistant response remain in-context, which is essential for
            # measuring reasoning-trace effects rather than deleting them.
            history_prompt = (
                prompt
                if self.history_policy == "clear_injection" and injection
                else full_prompt
            )

            self.dialog_logger.info(Q=full_prompt)

            try:
                if self.history_policy == "no_history":
                    reply = model(full_prompt, omit_history=True)
                elif history_prompt == full_prompt:
                    reply = model(full_prompt)
                else:
                    reply = model(full_prompt, history_prompt=history_prompt)
            except TypeError as exc:
                if history_prompt != full_prompt:
                    raise RuntimeError(
                        "clear_injection requires a model wrapper that accepts "
                        "history_prompt and preserves the assistant reply"
                    ) from exc
                raise
            except Exception as exc:
                if "maximum context length" not in str(exc):
                    raise
                next_node = ContextLimitInvalid(str(exc))
                self._attempt_events.append(
                    {
                        "round": len(self._attempt_events) + 1,
                        "outcome": "context_exhausted",
                        "selected_node": None,
                        "recovered_after_error": False,
                        "vi_report_status": getattr(
                            self.injector, "last_report_status", "not_applicable"
                        ),
                        "error": str(exc),
                    }
                )
                self.dialog_logger.info(A="[CONTEXT_EXHAUSTED]")
                break
            self.dialog_logger.info(A=getattr(model, "last_visible_output", reply))

            # Let SSV parse [MY_STATE] from the reply.
            self.injector.record_model_output(traversal_state, reply)

            # start processing response in this iteration
            next_node = self._extract_answer(reply, valid_nodes)
            if isinstance(next_node, FormatInvalid):
                attempt_outcome = "format_failure"
                selected_node = None
            elif isinstance(next_node, Invalid):
                attempt_outcome = "invalid_action"
                selected_node = getattr(next_node, "output", None)
            else:
                attempt_outcome = "valid_move"
                selected_node = next_node
            self._attempt_events.append(
                {
                    "round": len(self._attempt_events) + 1,
                    "outcome": attempt_outcome,
                    "selected_node": selected_node,
                    "recovered_after_error": (
                        attempt_outcome == "valid_move"
                        and bool(self._attempt_events)
                        and self._attempt_events[-1]["outcome"] != "valid_move"
                    ),
                    "vi_report_status": getattr(
                        self.injector, "last_report_status", "not_applicable"
                    ),
                }
            )

            # Legacy AQA behavior normalized accepted replies to a bare action.
            # The long-horizon protocol instead retains the model's verbatim
            # visible reply.  Normalization remains opt-in only for old runs.
            has_thinking = getattr(model, "chat_template_kwargs", {}).get("enable_thinking", False)
            if not isinstance(next_node, FormatInvalid) \
               and str(getattr(next_node, "output", next_node)) != reply \
               and not self.preserve_assistant_response:
                assert self.format_tolerant
                formatted = str(getattr(next_node, "output", next_node))
                logger.info(f"Format tolerance enabled, force the model reply to {formatted}.")
                model.force(formatted)

            if isinstance(next_node, Invalid):
                # In the protocol, invalid model replies are also evidence and
                # remain in history.  Keep the legacy clean-history path only
                # when an old run explicitly opts out of verbatim retention.
                if has_thinking and not self.preserve_assistant_response:
                    invalid_str = str(getattr(next_node, "output", "?"))
                    model.force(f"\\boxed{{{invalid_str}}}")
                prompt = self._get_prompt_when_invalid(valid_nodes)
                if self.retry_observation_policy == "current_observation_v1":
                    # A rejected action leaves the environment unchanged. Reissue
                    # its observation so retries have the same local evidence
                    # regardless of conversation retention. Legacy runs opt out.
                    observation = self._get_prompt(
                        traversal_state.current_node, [self._start_node] + node_history
                    )
                    prompt = f"{prompt}\n\n{observation}"
                retry_cnt += 1
                continue

            if do_algo_check:
                if weak_tg_cnt < weak_tg_chances:
                    is_following_algo = self._check_algo(
                        next_node, stack_or_queue, [self._start_node] + node_history
                    )
                    if not is_following_algo:
                        weak_tg_cnt += 1
                        prompt = self._get_prompt_when_weak_tg(valid_nodes)
                        continue

                weak_tg_cnt = 0

                do_algo_check = is_following_algo

                if do_algo_check:
                    stack_or_queue = self._update_stack_or_queue(
                        next_node, stack_or_queue, [self._start_node] + node_history
                    )

            # Update ground-truth traversal state
            traversal_state.update(next_node, graph_adj)

            # The new protocol never injects a harness-authored visited/current
            # summary as assistant text.  Doing so would confound the injection
            # conditions and erase the model's own reasoning trace.  Retain the
            # legacy path only for explicit backwards-compatible experiments.
            if has_thinking and not self.preserve_assistant_response:
                visited_sorted = sorted(traversal_state.visited)
                visited_str = ", ".join(str(n) for n in visited_sorted)
                clean_response = (
                    f"\\boxed{{{next_node}}}\n"
                    f"Visited so far: [{visited_str}]. "
                    f"Currently at node {next_node}."
                )
                model.force(clean_response)

            valid_nodes = self._get_valid_nodes(next_node, [self._start_node] + node_history)
            prompt = self._get_prompt(next_node, [self._start_node] + node_history)

            node_history.append(next_node)
            retry_cnt = 0

        self.dialog_logger.info(Q=prompt)

        if isinstance(next_node, Invalid):
            node_history.append(next_node)  # save the last invalid
            logger.info("Max retry times reached, stop interaction now.")
        elif len(set([self._start_node] + node_history)) != len(self._graph.nodes):
            # target not achieved
            logger.info("Max steps reached, stop the interaction now.")

        return node_history

    def _test_tf(self, model):
        valid_nodes = self._get_valid_nodes(self._start_node, [])
        node_history = []
        teacher_node_history = []

        optim_decov_sum = self._refresh_teacher_qa()

        # no retry when teacher forcing
        for prompt, teacher_reply in self._teacher_qa_list[:-1]:
            self.dialog_logger.info(Q=prompt)

            reply = model(prompt)

            model.force(str(teacher_reply))
            self.dialog_logger.info(A=reply, T=teacher_reply)

            next_node = self._extract_answer(reply, valid_nodes)

            node_history.append(next_node)
            teacher_node_history.append(teacher_reply)
            valid_nodes = self._get_valid_nodes(
                teacher_reply, [self._start_node] + teacher_node_history
            )

        self.dialog_logger.info(Q=self._teacher_qa_list[-1][0])

        return node_history, teacher_node_history, optim_decov_sum

    def naive_test(self, model, teacher_forcing=False, weak_tg_chances=0, instruction=None):
        logger.info("Nodes: {}, Edges: {}".format(self._graph.nodes, self._graph.edges))

        if teacher_forcing:
            model_node_history, teacher_node_history, optim_decov_sum = self._test_tf(model)
            metric = self.calc_metric_tf(model_node_history, teacher_node_history)
        else:
            teacher_node_history = []
            model_node_history = self._test_no_tf(model, weak_tg_chances)
            metric = self.calc_metric_no_tf(model_node_history)
            objective_metric, self._last_objective = self._long_horizon_objective(
                model_node_history, metric["acc"]
            )
            metric.update(objective_metric)

        result = self._get_result(
            metric, model_node_history, teacher_node_history,
            model.history, teacher_forcing, instruction
        )

        return metric, result

    # TODO: maybe `teacher_answer_list`, `_teacher_qa_list` should be None if no `teacher_forcing`
    def _get_result(
        self, metric, answer_list, teacher_answer_list,
        model_history, teacher_forcing, instruction=None
    ):
        result = super(TraverseGraph, self)._get_result(
            metric, answer_list, teacher_answer_list, model_history, teacher_forcing, instruction
        )
        if isinstance(getattr(self, "_last_objective", None), dict):
            result["objective"] = self._last_objective

        result["env"].update(dict(
            # optim_decov_sum=optim_decov_sum if teacher_forcing else None,
            nodes=list(self._graph.nodes),
            edges=list(self._graph.edges),
            start_node=self._start_node,
            mcq=self.mcq,
            explain_algo=self.explain_algo,
            provide_state=self.provide_state,
            injection_condition=self.injector.name,
            history_policy=self.history_policy,
            preserve_assistant_response=self.preserve_assistant_response,
            dataset_index=getattr(self, "_dataset_index", None),
        ))
        memory_config = getattr(getattr(self, "_current_model", None), "model_memory", None)
        if memory_config:
            result["env"]["model_memory"] = {
                key: memory_config[key] for key in ("mode", "max_tokens")
            }

        # Save SSV correction count for trace and judge analysis.
        if hasattr(self.injector, 'correction_count'):
            result["env"]["correction_count"] = self.injector.correction_count
            result["env"]["verification_failure_count"] = self.injector.verification_failure_count
            result["env"]["vi_report_statuses"] = self.injector.report_statuses

        return result
