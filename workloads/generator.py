"""Run from the repository root with python -m workloads.generator."""
import argparse
import asyncio
import csv
import json
from pathlib import Path
from time import perf_counter_ns

import httpx
import yaml

from .metrics import latency, summarize
from .prompts import conversation


async def parse_sse(response):
    arrivals, usage = [], {}
    async for line in response.aiter_lines():
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        event = json.loads(data)
        if event.get("error"):
            raise ValueError(event["error"])
        usage = event.get("usage") or usage
        for choice in event.get("choices", []):
            delta = choice.get("delta", {})
            if any(delta.get(k) for k in ("content", "reasoning", "reasoning_content")):
                arrivals.append(perf_counter_ns())
    else:
        raise ValueError("Incomplete stream without [DONE]")
    if not usage.get("completion_tokens"):
        raise ValueError("Missing completion token usage")
    return arrivals, usage


async def request(client, args, session, turn, prompt):
    group, size, count, messages = prompt
    row = dict(session_id=session, turn_idx=turn, prefix_id=group, prefix_tokens=size,
               prompt_tokens=count, completion_tokens=0, status_code=0, routed_backend=None,
               prefix_affinity=None, error=None, sla_compliant=False, ttft_ms=None,
               tpot_ms=None, itl_ms=None, itl_ms_list=[], e2e_ms=None)
    payload = dict(model=args.model, messages=messages, max_tokens=args.max_tokens,
                   temperature=0, stream=True, stream_options={"include_usage": True})
    start = perf_counter_ns()
    try:
        if args.dry_run:
            tokens = min(8, args.max_tokens)
            row.update(status_code=200, completion_tokens=tokens)
            arrivals = [start + 100_000_000 + i * 20_000_000 for i in range(tokens)]
            end = arrivals[-1]
        else:
            async with client.stream("POST", args.base_url.rstrip("/") + "/chat/completions",
                                     json=payload) as response:
                row.update(status_code=response.status_code,
                           routed_backend=response.headers.get("X-Routed-Backend"),
                           prefix_affinity=response.headers.get("X-Prefix-Affinity"))
                response.raise_for_status()
                arrivals, usage = await parse_sse(response)
                end = perf_counter_ns()
                row.update(prompt_tokens=usage["prompt_tokens"], completion_tokens=usage["completion_tokens"])
        row.update(latency(start, arrivals, end, row["completion_tokens"]))
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        row.update(error=str(exc) or type(exc).__name__, e2e_ms=(perf_counter_ns() - start) / 1e6)
    return row


async def run(args):
    limit = asyncio.Semaphore(args.concurrency)
    # Validate every session before submitting even the warmups.
    for session in range(args.sessions):
        for _, _, count, _ in conversation(args, session):
            if count + args.max_tokens > args.max_model_len:
                raise ValueError("Prompt exceeds context window")

    async with httpx.AsyncClient(timeout=180) as client:
        async def run_session(session):
            if not args.dry_run:
                delay = args.config.get("burst_interval_s", 0)
                await asyncio.sleep(delay * (session // max(1, args.concurrency // 2)))
            rows = []
            for turn, prompt in enumerate(conversation(args, session)):
                async with limit:
                    rows.append(await request(client, args, session, turn, prompt))
            return rows

        for i in range(args.warmup):
            warm = await request(client, args, 0, 0, next(conversation(args, 0)))
            if warm["error"]:
                raise RuntimeError(f"Warmup {i} failed: {warm['error']}")
        start = perf_counter_ns()
        batches = await asyncio.gather(*(run_session(i) for i in range(args.sessions)))
        seconds = (perf_counter_ns() - start) / 1e9
    rows = [r for batch in batches for r in batch]
    if args.dry_run:
        waves = (args.sessions + args.concurrency - 1) // args.concurrency
        seconds = waves * args.turns * rows[0]["e2e_ms"] / 1000
    summary = summarize(rows, seconds)
    summary.update(dry_run=args.dry_run, profile=args.profile, model=args.model,
                   concurrency=args.concurrency, turns=args.turns, seed=args.seed,
                   max_prompt_tokens=max(r["prompt_tokens"] for r in rows),
                   max_tokens=args.max_tokens, max_model_len=args.max_model_len)
    return summary, rows


def write_results(output, summary, rows):
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    with output.with_suffix(".jsonl").open("w") as trace, output.with_suffix(".csv").open("w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            trace.write(json.dumps(row) + "\n")
            writer.writerow(row)


def main(argv=None):
    profiles = yaml.safe_load(Path(__file__).with_name("profiles.yaml").read_text())["profiles"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=profiles, default="rag_shared_prefix")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen3-8B-AWQ")
    parser.add_argument("--output", type=Path, help="File stem for JSON, JSONL and CSV")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=0)
    for key, default in [("concurrency", 4), ("turns", 4), ("sessions", None),
                         ("num-shared-prefixes", None), ("prefix-tokens", None),
                         ("max-model-len", 16384), ("max-tokens", 256)]:
        parser.add_argument("--" + key, type=int, default=default)
    args = parser.parse_args(argv)
    if args.warmup < 0 or any(type(v) is int and v < 1 for k, v in vars(args).items()
                              if k not in ("seed", "warmup")):
        parser.error("Counts must be positive and warmup nonnegative")
    args.config = profiles[args.profile]
    args.sessions = args.sessions or args.concurrency
    try:
        summary, rows = asyncio.run(run(args))
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    output = args.output or Path("results/dry-run" if args.dry_run else "results/benchmark")
    write_results(output, summary, rows)
    print(json.dumps(summary, indent=2))
    return int(summary["error_rate"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
