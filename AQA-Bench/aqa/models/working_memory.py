"""Model-authored JSON memory; never reads the evaluator's traversal state."""
import json
from functools import lru_cache
from threading import Lock


_tokenizer_lock = Lock()


@lru_cache(maxsize=4)
def _load_tokenizer(path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)


def memory_tokenizer(path):
    # Workers share an immutable tokenizer, but never share working memory.
    with _tokenizer_lock:
        return _load_tokenizer(path)


def serialize_memory(value):
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON keys are not allowed")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"Non-JSON value: {value}")


class WorkingMemory:
    def __init__(self, max_tokens, count_tokens):
        self.max_tokens = max_tokens
        self.count_tokens = count_tokens
        self.value = {}
        self.error = None

    def inject(self, observation):
        feedback = f"Memory response rejected: {self.error}\n" if self.error else ""
        return (f"{feedback}Your saved memory (JSON):\n{serialize_memory(self.value)}"
                f"\n\nCurrent environment observation:\n{observation}")

    def accept(self, reply):
        """Commit valid memory even when the proposed graph action is illegal.

        Malformed/oversized responses commit neither an action nor a memory
        update. The traversal's existing retry budget decides whether to retry.
        """
        event = {"memory_before": self.value, "memory_status": "rejected"}
        try:
            payload = json.loads(reply, object_pairs_hook=_unique_object,
                                 parse_constant=_invalid_constant)
            if not isinstance(payload, dict) or set(payload) != {"next_node", "memory"}:
                raise ValueError('Expected exactly "next_node" and "memory"')
            if type(payload["next_node"]) is not int or payload["next_node"] < 0:
                raise ValueError("next_node must be a nonnegative integer")
            if not isinstance(payload["memory"], dict):
                raise ValueError("memory must be a JSON object")
            encoded = serialize_memory(payload["memory"])
        except (ValueError, TypeError, RecursionError) as exc:
            self.error = str(exc)
        else:
            # Tokenizer/runtime failures are infrastructure failures, not model errors.
            tokens = self.count_tokens(encoded)
            event["memory_tokens"] = tokens
            if tokens > self.max_tokens:
                self.error = f"Memory uses {tokens} tokens; limit is {self.max_tokens}"
            else:
                self.value = payload["memory"]
                self.error = None
                event.update(memory_status="accepted", memory_after=self.value)
                return f'\\boxed{{{payload["next_node"]}}}', event
        event.update(memory_error=self.error, memory_after=self.value)
        # Deliberately cannot be interpreted as a node by the legacy parser.
        return "[INVALID_MEMORY_RESPONSE]", event
