"""Offline Qwen3 prompts with deterministic replay of synthetic assistant turns."""
from random import Random

# Qwen3 splits these space-prefixed words and individual digits into one token each.
WORDS = "timeout retry error success warning failure update connection server request".split()
HEADER = "Use this incident log to answer questions.\n"  # 8 tokens


def prefix(size, prefix_id, seed):
    if size < 9:
        raise ValueError("Insufficient context for the incident log")
    rng = Random(f"{seed}:{prefix_id}")
    return HEADER + "".join(" " + word for word in rng.choices(WORDS, k=size - 8))


def conversation(args, session):
    profile = args.config
    lengths = args.prefix_tokens or profile["prefix_tokens"]
    requested = lengths[session % len(lengths)] if isinstance(lengths, list) else lengths
    groups = args.num_shared_prefixes or profile.get("num_shared_prefixes", args.sessions)
    group = session % groups
    history = profile.get("history_tokens_per_turn", 0)
    # ChatML: system framing + assistant generation marker = 8 tokens.
    # Reserve the entire conversation before selecting one fixed prefix.
    questions = [f"Review incident {session}{i}. Summarize the risks." for i in range(args.turns)]
    costs = [15 + len(str(session)) + len(str(i)) for i in range(args.turns)]
    overhead = 8 + sum(costs) + (args.turns - 1) * (8 + history)
    available = args.max_model_len - args.max_tokens - overhead
    if requested == 16384 and args.max_model_len <= 16384:
        requested = 15360
    size = min(requested, available)
    block = prefix(size, group, args.seed)
    messages = [{"role": "system", "content": block}]
    count = size + 8
    for turn, question in enumerate(questions):
        messages.append({"role": "user", "content": question})
        count += costs[turn]
        yield f"{args.seed}:{group}:{size}", size, count, messages.copy()
        # Fixed replies make histories identical across engine comparisons.
        messages.append({"role": "assistant", "content": "Review pending." + " event" * history})
        count += 8 + history
