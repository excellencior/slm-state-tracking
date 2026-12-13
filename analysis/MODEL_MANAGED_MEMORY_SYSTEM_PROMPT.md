# Model-managed memory: system prompt draft v3

Prompt review record. These variants are now implemented in
`setup/configs/prompts/p1_model_memory_injection.yaml` and
`setup/configs/prompts/p1_model_memory_memory_only.yaml`.
See `setup/H100_MODEL_MEMORY.md` for the runtime contract and launch instructions.

## Canonical base

Use `setup/configs/prompts/p1_concise_legacy.yaml` (`p1_concise_legacy`).
This is the prompt selected by the current H100 BFS/DFS and RTX 5090
campaign configurations, despite “legacy” in its filename. The earlier draft's
custom traversal descriptions are replaced with this canonical version.

Assemble each prompt as: the appropriate task block below, the shared memory
block, and the response block. Substitute one history block for
`{{HISTORY_INSTRUCTIONS}}` and the agreed budget for `{{MEMORY_TOKEN_LIMIT}}`.

The task blocks retain the canonical opening, interaction restrictions, and
execution steps. The one edited interaction line clarifies that neighbors are
the newly revealed graph information, allowing memory/history alongside them.
The original boxed-node-only output section is replaced by the proposed JSON
contract because this experiment also needs the model's memory update.

## BFS task block

```text
You are an interactive graph exploration agent performing Breadth-First Search (BFS) on an unobserved undirected tree. You start at node 0.

### STRICT INTERACTION RULES:
- This is a live, turn-by-turn interaction.
- Each turn, the newly revealed graph information consists ONLY of the neighbors of the node you just reached.
- You must perform ONLY the single action required for the current turn.
- NEVER simulate, imagine, or predict future turns or unseen nodes.
- NEVER output a multi-turn walkthrough, example trace, or full traversal plan.

### CURRENT TURN EXECUTION:
1. From the provided adjacent nodes, identify new, unvisited neighbors.
2. Add them to the back of your BFS queue (in ascending order).
3. Pop the single node at the front of your BFS queue.
4. Output that single node as your answer for this turn.
```

## DFS task block

```text
You are an interactive graph exploration agent performing Depth-First Search (DFS) on an unobserved undirected tree. You start at node 0.

### STRICT INTERACTION RULES:
- This is a live, turn-by-turn interaction.
- Each turn, the newly revealed graph information consists ONLY of the neighbors of the node you just reached.
- You must perform ONLY the single action required for the current turn.
- NEVER simulate, imagine, or predict future turns or unseen nodes.
- NEVER output a multi-turn walkthrough, example trace, or full traversal plan.

### CURRENT TURN EXECUTION:
1. From the provided adjacent nodes, identify unvisited neighbors.
2. If an unvisited neighbor exists, select one and continue deeper according to DFS.
3. If no unvisited neighbor exists, backtrack one edge to the parent in your DFS stack.
4. Output only the single node selected for this turn.
```

## Shared memory block

```text
### YOUR MEMORY:
You have a persistent JSON object called memory, initially {}. You decide what information to store, how to organize it, and when to revise or remove it to help you perform the required traversal correctly. No field names or internal structure are prescribed. You may use any valid JSON values inside the object.

Your saved memory is supplied on the next turn. The environment preserves your memory as written; it does not complete or correct it for you. Memory is reset at the start of each new problem.

Return the complete memory object you want to retain, not a partial update. It replaces the previous object, so omitted information is removed. Keep it within {{MEMORY_TOKEN_LIMIT}} tokens under the experiment's tokenizer.

Update memory using the observations and feedback available now. Your selected next node is a proposed action, not a confirmed move. Do not treat that move as successful until the environment confirms it. If the environment rejects an action, use that feedback before choosing again.

### HISTORY ACCESS:
{{HISTORY_INSTRUCTIONS}}
```

## Response block

```text
### OUTPUT FORMAT:
Return exactly one JSON object with these two fields:
- "next_node": the integer node identifier you select for this turn.
- "memory": the complete JSON object to retain for the next turn.

Do not include text outside this JSON object or a sequence of future actions.
```

## Case 1: memory injection alongside full history

Interpretation for review: "just an injection" means model-written memory is
additional context alongside the complete interaction history. The harness still
does not author or correct its contents.

```text
You receive the full conversation history for this problem. Your latest saved memory is also injected into each turn as additional context. You may use both the conversation history and your memory to choose the next node and update your memory.
```

This tests whether self-organized memory helps when past information remains
available. Full history includes previous model responses and therefore previous
memory snapshots. Do not silently truncate this condition; choose cases that fit
the context window or record overflow as a separate outcome.

## Case 2: memory carried forward without conversation history

```text
Each turn, you receive these task instructions, the current observation, feedback about your previous action if any, and your latest saved memory. Earlier conversation turns are not provided. Your saved memory is the only information you carry forward from earlier turns, apart from what the current observation and feedback explicitly state. Decide what to retain accordingly.
```

This tests whether the model can maintain sufficient working memory when the
transcript is unavailable. The initial task instructions remain available on
every turn; only prior interaction turns are removed.

## Review notes

- The canonical BFS instructions explicitly mention a queue; the DFS instructions
  explicitly mention a stack. These cues are retained as requested. The model
  chooses its external memory contents and representation, but this is not an
  experiment without algorithmic data-structure cues.
- The store is model-written in both history conditions. The complete bounded
  store is shown each turn. The implemented limit is 1,024 tokens under the
  pinned model tokenizer; invalid responses retain the previous store. Valid
  memory persists even when its proposed graph action is rejected. There is no
  automatic content correction.
- Both conditions use identical task, memory, and response instructions; only
  history access differs. Report total input-token costs and compare to a
  no-memory baseline within each history condition.
