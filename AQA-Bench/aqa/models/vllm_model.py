import os
import re
import time

from loguru import logger

from openai import OpenAI

from .build import MODELS


@MODELS.register()
class VLLMModel:
    """
    OpenAI-client-based model wrapper for AQA-Bench.

    Connects to a running `vllm serve` instance via the OpenAI-compatible
    API.  The server handles chat templates, reasoning parsing, and
    thinking/answer separation — this client just sends messages and
    reads back the answer from `message.content`.

    Usage:
        # 1. Start the server (separate terminal):
        vllm serve <model> --reasoning-parser deepseek_r1

        # 2. Use this class:
        model = VLLMModel(model_id="<model>", api_base="http://localhost:8000/v1")
        model.reset(instruction)
        answer = model(prompt)

    Implements the same interface as Llama3, Deepseek, etc.:
        reset(instruction) / __call__(prompt) / force(new_reply) /
        add_history(qa_lists) / revoke(n)
    """

    def __init__(
        self,
        model_id,
        max_new_tokens=128,
        temperature=0.0,
        top_p=1.0,
        top_k=None,
        presence_penalty=0.0,
        seed=None,
        api_base="http://localhost:8000/v1",
        enable_thinking=False,
        thinking_token_budget=None,
        model_memory=None,
        **kwargs,  # absorb unused offline args (gpu_memory, max_model_len, etc.)
    ):
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.presence_penalty = presence_penalty
        self.seed = seed
        self.thinking_token_budget = thinking_token_budget
        self.model_memory = model_memory
        self._memory_tokenizer = None
        if model_memory:
            from .working_memory import memory_tokenizer
            self._memory_tokenizer = memory_tokenizer(model_memory["tokenizer_path"])

        # Connect to the vllm serve instance
        self.client = OpenAI(api_key="EMPTY", base_url=api_base)
        logger.info(f"[VLLMModel] Connecting to vLLM server at {api_base}")
        logger.info(f"[VLLMModel] Model: {model_id}")

        # Chat template kwargs — sent per-request via extra_body.
        # For hybrid models (Qwen3, Gemma4), enable_thinking controls
        # whether the model uses its thinking mode.
        # For DeepSeek R1, the server's --reasoning-parser handles it
        # and this kwarg is ignored (not sent).
        self.chat_template_kwargs = {}
        if enable_thinking:
            self.chat_template_kwargs["enable_thinking"] = True
            logger.info("[VLLMModel] Thinking mode ENABLED (via chat_template_kwargs)")
        else:
            # Explicitly disable for hybrid models that default to thinking
            self.chat_template_kwargs["enable_thinking"] = False

        if kwargs:
            logger.info(f"[VLLMModel] Ignored kwargs (server-side): {list(kwargs.keys())}")

        self.reset()

    def close(self):
        """Release the HTTP pool owned by this trajectory worker."""
        self.client.close()

    def reset(self, instruction=None):
        """Clear conversation history and set system instruction."""
        self.instruction = instruction
        self.history = []
        self.reasoning_history = []
        self.request_history = []
        self.working_memory = None
        if self.model_memory:
            from .working_memory import WorkingMemory
            self.working_memory = WorkingMemory(
                self.model_memory["max_tokens"],
                lambda text: len(self._memory_tokenizer.encode(text, add_special_tokens=False)),
            )

    def __call__(self, prompt, *, history_prompt=None, omit_history=False):
        """
        Generate a response for the given prompt.
        Appends (history_prompt, visible model response) to self.history.

        ``history_prompt`` permits the clear-injection condition to send the
        injected prompt for the current completion while retaining only the
        environment prompt in future context. It must never alter the model's
        assistant response.

        Returns a parser-safe answer string. The user-visible response remains
        verbatim in ``history`` and ``last_visible_output`` for subsequent
        turns and LLM-as-judge packaging.
        """
        if self.working_memory is not None:
            if history_prompt is not None:
                raise ValueError("Model-managed memory cannot use clear_injection")
            prompt = self.working_memory.inject(prompt)
        messages = self._build_messages(prompt, omit_history=omit_history)

        extra_body = {}
        if self.chat_template_kwargs:
            extra_body["chat_template_kwargs"] = self.chat_template_kwargs
        if self.thinking_token_budget is not None:
            extra_body["thinking_token_budget"] = self.thinking_token_budget
        if self.top_k is not None:
            extra_body["top_k"] = self.top_k

        request_kwargs = dict(
            model=self.model_id,
            messages=messages,
            temperature=self.temperature,
            top_p=self.top_p,
            presence_penalty=self.presence_penalty,
            max_tokens=self.max_new_tokens,
            extra_body=extra_body if extra_body else None,
        )
        if self.model_memory and self.model_memory.get("constrained_json"):
            request_kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "model_memory_action",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "next_node": {"type": "integer", "minimum": 0},
                            "memory": {"type": "object", "additionalProperties": True},
                        },
                        "required": ["next_node", "memory"],
                        "additionalProperties": False,
                    },
                },
            }
        if self.seed is not None:
            request_kwargs["seed"] = self.seed

        started_at = time.time()
        response = self.client.chat.completions.create(**request_kwargs)
        elapsed_seconds = time.time() - started_at

        choice = response.choices[0]
        msg = choice.message
        visible_output = msg.content or ""
        self.last_visible_output = visible_output

        # Extract reasoning content (if provided by server/parser)
        reasoning = (
            getattr(msg, "reasoning_content", None)
            or getattr(msg, "reasoning", None)
            or ""
        )

        # Safety fallback: if the server didn't strip thinking tokens
        clean = self._strip_thinking(visible_output).strip()

        if reasoning:
            logger.info(f"[VLLMModel] Thinking ({len(reasoning)} chars), Answer ({len(clean)} chars)")

        self.history.append((history_prompt if history_prompt is not None else prompt, visible_output))
        self.reasoning_history.append(reasoning)
        usage = getattr(response, "usage", None)
        if usage is not None and hasattr(usage, "model_dump"):
            usage = usage.model_dump()
        elif usage is not None:
            usage = getattr(usage, "__dict__", str(usage))
        self.request_history.append(
            {
                # The prompt actually sent for this generation may include an
                # injection. ``retained_user_prompt`` is the user turn that
                # will appear in the *next* model context under the selected
                # history policy.
                "actual_user_prompt": prompt,
                "retained_user_prompt": history_prompt if history_prompt is not None else prompt,
                "visible_assistant_reply": visible_output,
                "separately_captured_reasoning": reasoning,
                "elapsed_seconds": elapsed_seconds,
                "usage": usage,
                "sampling": {
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                    "top_k": self.top_k,
                    "presence_penalty": self.presence_penalty,
                    "max_tokens": self.max_new_tokens,
                    "seed": self.seed,
                },
            }
        )
        if self.working_memory is not None:
            clean, memory_event = self.working_memory.accept(clean)
            self.request_history[-1].update(
                model_memory=memory_event,
                context_history_turns=(0 if omit_history or self.model_memory["mode"] == "memory_only"
                                       else len(self.history) - 1),
            )
        return clean

    def force(self, new_reply):
        """
        Replace the last response in history with a corrected version.
        This is how AQA-Bench keeps context clean: after extracting the
        integer from a verbose response, it forces the history to just
        the integer string.
        """
        assert len(self.history) > 0, "Cannot force with empty history"
        self.history[-1] = (self.history[-1][0], new_reply, *self.history[-1][1:])

    def add_history(self, qa_lists):
        """Add example conversations to history (for few-shot)."""
        for qa_list in qa_lists:
            self.history += qa_list
            self.reasoning_history.append("")

    def revoke(self, n=1):
        """Remove the last n entries from history."""
        assert 0 <= n <= len(self.history)
        if n == 0:
            return
        self.history = self.history[:-n]
        self.reasoning_history = self.reasoning_history[:-n]
        self.request_history = self.request_history[:-n]

    # ── Internal ─────────────────────────────────────────────────────

    def _build_messages(self, prompt, *, omit_history=False):
        """Build chat messages from history + current prompt."""
        messages = []

        if self.instruction is not None:
            messages.append({"role": "system", "content": self.instruction})

        context_history = [] if omit_history or (
            self.model_memory and self.model_memory["mode"] == "memory_only"
        ) else self.history
        for qa in context_history:
            q, a = qa[0], qa[1]
            if a is None:
                a = ""
            messages.append({"role": "user", "content": q})
            messages.append({"role": "assistant", "content": str(a)})

        messages.append({"role": "user", "content": prompt})

        return messages

    @staticmethod
    def _strip_thinking(text):
        """
        Strip thinking/reasoning blocks from model outputs.
        Returns only the final answer portion.

        This is a safety fallback for when the server's reasoning-parser
        is not active.  When it IS active, message.content already has
        thinking stripped and this is a no-op.

        Handles multiple thinking formats:
        1. <think>...</think> (DeepSeek, Qwen3, etc.)
        2. <|channel>thought...<channel|> (Gemma 4)
        3. No tags at all → return as-is
        """
        # ── Gemma 4 format: <|channel>thought...<channel|>answer ──
        if "<channel|>" in text:
            parts = re.split(r"<channel\|>\s*", text, maxsplit=1)
            if len(parts) > 1 and parts[1].strip():
                return parts[1].strip()

        # Gemma 4 unclosed: <|channel> present but no closing tag
        if "<|channel>" in text:
            return re.sub(r"<\|channel>.*", "", text, flags=re.DOTALL).strip()

        # ── DeepSeek / Qwen3 format: <think>...</think> ──
        if "</think>" in text:
            parts = re.split(r"</think>\s*", text, maxsplit=1)
            if len(parts) > 1 and parts[1].strip():
                return parts[1].strip()
            return ""

        # <think> present but unclosed (generation cut off mid-thought)
        if "<think>" in text:
            return re.sub(r"<think>.*", "", text, flags=re.DOTALL).strip()

        return text
