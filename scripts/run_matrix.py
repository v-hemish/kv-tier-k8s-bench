#!/usr/bin/env python3
"""Run 48 deployment cells, each with two independently measured workloads."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import re
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import httpx
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from workloads.metrics import compliant, summarize
from workloads.prompts import conversation
from workloads.generator import write_results

TARGETS = {"vllm-1x": "deploy-vllm", "sglang-hicache-1x": "deploy-sglang",
           "2x-round-robin": "deploy-sglang-2x-rr", "2x-prefix-aware": "deploy-sglang-2x-prefix"}
CONCURRENCY = (1, 4, 8, 16)
PREFIXES = (2048, 8192, 15360)
PROFILES = ("rag_shared_prefix", "long_context_thrash")
SETTINGS = yaml.safe_load((ROOT / "workloads/profiles.yaml").read_text())["profiles"]
PROM = "http://127.0.0.1:9090/api/v1/query"
HEALTH = "http://127.0.0.1:8000/health"
TOKENS = 128
GIB = 2**30


def simulate(config, c, p, profile, seed):
    """Illustrative capacity/traffic model, intentionally independent of GPU access."""
    dual = config.startswith("2x")
    shared = profile == PROFILES[0]
    rr = config == "2x-round-robin"
    host = 12 if dual else 10 if config == "sglang-hicache-1x" else 0
    # 144 KiB/token. Two weight copies leave much less device KV space.
    capacity = 1.6 if dual else 6.5
    working = ((1 if shared else c) * p + c * (128 if shared else 872)) * 144 / 1048576
    if rr or (dual and shared and c > 4):
        working *= 1.35
    hbm = min(1, working / capacity)
    excess = max(0, working - capacity)
    dram = min(1, excess / host) if host else None
    locality = 1.0
    if rr:
        locality = 0.57
    elif dual:
        locality -= 0.18 * max(0, 1 - 4 / c)
    resident = min(1, capacity / working)
    offloaded = min(1 - resident, host / working)
    hit = (1 - 1 / (4 * (c if shared else 1))) * locality * (resident + offloaded)
    args = SimpleNamespace(config=SETTINGS[profile], prefix_tokens=p, num_shared_prefixes=None,
                           sessions=c, turns=4, max_model_len=16384, max_tokens=TOKENS, seed=seed)
    rows = []
    for session in range(c):
        for turn, (group, size, count, _) in enumerate(conversation(args, session)):
            if size != p or count + TOKENS > 16384:
                raise ValueError(f"Invalid prompt budget: {profile} {c} {p} {count}")
            cold = turn == 0 and (not shared or session == 0)
            reuse = 0 if cold else locality * (resident + offloaded)
            # 22k prefill tokens/s, 20 GiB/s host reload, plus queueing.
            reload_ms = 0 if cold else offloaded * locality * p * 144 * 1024 / GIB / 20 * 1000
            queue = (c - 1) * (6 + (1 - hit) * p / 650) * (1.3 if dual else 1)
            ttft = 22 + (count - p * reuse) / 22 + reload_ms + queue * (session + 1) / c
            tpot = (13 + 1.7 * c + 11 * (1 - hit) + 3 * hbm) * (1.17 if dual else 1)
            rows.append(dict(dry_run=True, session_id=session, turn_idx=turn, prefix_id=group,
                             prefix_tokens=p, prompt_tokens=count, completion_tokens=TOKENS,
                             ttft_ms=ttft, tpot_ms=tpot, itl_ms=tpot, itl_ms_list=[tpot]*(TOKENS-1),
                             e2e_ms=ttft + (TOKENS-1)*tpot, sla_compliant=compliant(ttft, tpot),
                             error=None, status_code=200))
    seconds = max(sum(r["e2e_ms"] for r in rows if r["session_id"] == i) for i in range(c)) / 1000
    telemetry = dict(kv_occupancy=hbm, hicache_utilization=dram, prefix_hit_rate=hit,
                     affinity_hit_rate=(0 if rr else locality * 0.75) if dual else None)
    return summarize(rows, seconds), rows, telemetry


def deploy(config, directory):
    # Make owns the Helm release, image import and single/dual GPU transition.
    subprocess.run(["make", TARGETS[config], "HICACHE_GIB=10"], cwd=ROOT, check=True)
    with httpx.Client(trust_env=False, timeout=5) as client:
        for _ in range(60):
            try:
                if client.get(HEALTH).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(2)
        else:
            raise RuntimeError(f"Engine unhealthy at {HEALTH}")
    for name, command in {
        "pods": ["kubectl", "--context", "k3d-kv-tier-bench", "-n", "kv-bench", "get", "pods",
                 "-o", "jsonpath={range .items[*]}{.metadata.name} {.status.containerStatuses[*].imageID}{'\\n'}{end}"],
        "values": ["helm", "get", "values", "kv-bench", "--kube-context", "k3d-kv-tier-bench",
                   "-n", "kv-bench", "--all"],
    }.items():
        (directory / f"{name}.txt").write_bytes(subprocess.check_output(command))


def snapshot(config):
    sg = config != "vllm-1x"
    queries = {
        "kv_occupancy": "avg(sglang:token_usage)" if sg else
            "avg(vllm:kv_cache_usage_perc) or avg(vllm:gpu_cache_usage_perc)",
        "prefix_hit_rate": "avg(sglang:cache_hit_rate)" if sg else "avg(vllm:prefix_cache_hit_rate)",
    }
    if sg:
        queries["hicache_utilization"] = "sum(sglang:hicache_host_used_tokens) / sum(sglang:hicache_host_total_tokens)"
    else:
        queries.update(hits="sum(vllm:prefix_cache_hits_total)", queries="sum(vllm:prefix_cache_queries_total)")
    if config.startswith("2x"):
        queries.update(affinity="sum(router_prefix_affinity_hits_total)", requests="sum(router_requests_total)")
    result = {}
    with httpx.Client(trust_env=False, timeout=10) as client:
        for key, query in queries.items():
            # Restrict aggregate counters to the benchmark namespace.
            query = re.sub(r"(?:vllm:|sglang:|router_)\w+", r'\g<0>{namespace="kv-bench"}', query)
            response = client.get(PROM, params={"query": query})
            response.raise_for_status()
            samples = response.json()["data"]["result"]
            value = float(samples[0]["value"][1]) if samples else None
            result[key] = value if value is not None and math.isfinite(value) else None
    return result


def ratio(before, after, num, den):
    if any(s.get(k) is None for s in (before, after) for k in (num, den)):
        return None
    n, d = after[num] - before[num], after[den] - before[den]
    return n / d if 0 <= n <= d and d > 0 else None


def generate(path, c, p, profile, seed, warm=False):
    cmd = [sys.executable, "-m", "workloads.generator", "--profile", profile,
           "--concurrency", str(1 if warm else c), "--sessions", str(5 if warm else c),
           "--turns", str(1 if warm else 4), "--prefix-tokens", str(p),
           "--max-tokens", str(TOKENS), "--seed", str(seed), "--output", str(path)]
    started = time.time_ns()
    result = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.DEVNULL)
    if result.returncode and (warm or result.returncode != 1 or not path.with_suffix(".json").exists()
                              or path.with_suffix(".json").stat().st_mtime_ns < started):
        result.check_returncode()
    return json.loads(path.with_suffix(".json").read_text())


def measure(config, c, p, profile, seed, path, dry):
    if dry:
        summary, rows, telemetry = simulate(config, c, p, profile, seed)
        summary.update(dry_run=True, seed=seed, profile=profile)
        write_results(path, summary, rows)
    else:
        time.sleep(6)  # Allow a full 5 s scrape after warmup or the previous workload.
        before = snapshot(config)
        summary = generate(path, c, p, profile, seed)
        time.sleep(6)
        after = snapshot(config)
        (path.parent / f"{profile}-prom.json").write_text(json.dumps(dict(before=before, after=after), indent=2))
        hit = ratio(before, after, "hits", "queries")
        if after["kv_occupancy"] is None or (hit is None and after["prefix_hit_rate"] is None):
            print(f"WARNING: missing engine telemetry for {path}", file=sys.stderr)
        telemetry = dict(kv_occupancy=after["kv_occupancy"], hicache_utilization=after.get("hicache_utilization"),
                         prefix_hit_rate=after["prefix_hit_rate"] if hit is None else hit,
                         affinity_hit_rate=ratio(before, after, "affinity", "requests"))
    ok = summary["p99_sla_compliant"]
    return dict(config=config, concurrency=c, prefix_tokens=p, profile=profile, seed=seed, dry_run=dry,
                ttft_p99_ms=summary["ttft_ms"]["p99"], tpot_p99_ms=summary["tpot_ms"]["p99"],
                error_rate=summary["error_rate"], p99_sla_compliant=ok,
                requests_per_second=summary["requests_per_second"], sla_pass_ratio=summary["sla_pass_ratio"],
                good_requests_per_second=summary["good_requests_per_second"],
                good_output_tokens_per_second=summary["good_output_tokens_per_second"],
                goodput_rps=summary["good_requests_per_second"] if ok else 0,
                goodput_tps=summary["good_output_tokens_per_second"] if ok else 0, **telemetry)


def save(directory, run_id, dry, cells):
    rows = [row for cell in cells for row in cell["profiles"]]
    maxima = []
    for config, p, profile in sorted({(r["config"], r["prefix_tokens"], r["profile"]) for r in rows}):
        passed = [r for r in rows if (r["config"], r["prefix_tokens"], r["profile"]) ==
                  (config, p, profile) and r["p99_sla_compliant"]]
        maxima.append(dict(config=config, prefix_tokens=p, profile=profile,
                           max_concurrency=max((r["concurrency"] for r in passed), default=None),
                           max_goodput_rps=max((r["goodput_rps"] for r in passed), default=0),
                           max_goodput_tps=max((r["goodput_tps"] for r in passed), default=0)))
    data = dict(run_id=run_id, dry_run=dry, cell_count=len(cells), cells=cells, maxima=maxima)
    stem = directory / "matrix_summary"
    stem.with_suffix(".json.tmp").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    with stem.with_suffix(".csv.tmp").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for suffix in (".csv", ".json"):
        stem.with_suffix(suffix + ".tmp").replace(stem.with_suffix(suffix))


def selection(values, options):
    if not values:
        return list(options)
    selected = list(dict.fromkeys(v for group in values for v in group.split(",")))
    if not set(selected) <= set(map(str, options)):
        raise SystemExit(f"Choose from {list(options)}")
    return [v for v in options if str(v) in selected]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--configs", nargs="+")
    parser.add_argument("--concurrency", "--concurrencies", nargs="+")
    parser.add_argument("--prefix-tokens", "--prefixes", nargs="+")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--run-id")
    parser.add_argument("--resume", nargs="?", const="latest", metavar="RUN_ID")
    args = parser.parse_args()
    root = args.results_dir.resolve()
    dry = args.dry_run
    run_id = args.run_id or ("sim-" if dry else "live-") + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    if args.resume:
        if args.resume != "latest":
            run_id = args.resume
        elif not args.run_id:
            latest = root / ("last-sim" if dry else "last-live")
            if not latest.is_file():
                parser.error("No previous run for this mode")
            run_id = latest.read_text().strip()
    if Path(run_id).name != run_id or run_id in ("", ".", ".."):
        parser.error("Invalid run ID")
    grid = list(itertools.product(selection(args.configs, TARGETS),
                                  selection(args.concurrency, CONCURRENCY),
                                  selection(args.prefix_tokens, PREFIXES)))
    directory = root / run_id
    manifest = dict(dry_run=dry, grid=[list(x) for x in grid])
    if args.resume:
        if not (directory / "manifest.json").is_file():
            parser.error(f"No manifest for {run_id}")
        old = json.loads((directory / "manifest.json").read_text())
        if not any((args.configs, args.concurrency, args.prefix_tokens)):
            grid = old["grid"]
            manifest["grid"] = grid
        if old != manifest:
            parser.error("Resume requires matching mode and filters")
    else:
        if directory.exists():
            parser.error(f"Run {run_id} exists. Use --resume or choose another ID")
        directory.mkdir(parents=True)
        (directory / "manifest.json").write_text(json.dumps(manifest))
        (root / ("last-sim" if dry else "last-live")).write_text(run_id)
    cells = []
    for index, (config, c, p) in enumerate(grid):
        folder = directory / f"{config}-c{c}-p{p}"
        folder.mkdir(exist_ok=True)
        checkpoint = folder / "cell.json"
        if args.resume and checkpoint.exists():
            cells.append(json.loads(checkpoint.read_text()))
            continue
        seed = int.from_bytes(hashlib.sha256(f"{run_id}-{index}".encode()).digest()[:4])
        if not dry:
            deploy(config, folder)
            generate(folder / "warmup", c, p, PROFILES[0], seed, warm=True)
        rows = [measure(config, c, p, profile, seed+i+1, folder / profile, dry)
                for i, profile in enumerate(PROFILES)]
        cell = dict(config=config, concurrency=c, prefix_tokens=p, profiles=rows)
        checkpoint.with_suffix(".tmp").write_text(json.dumps(cell))
        checkpoint.with_suffix(".tmp").replace(checkpoint)
        cells.append(cell)
        print(f"{len(cells)}/{len(grid)} {folder.name}", flush=True)
    for location in (directory, root):
        save(location, run_id, dry, cells)
    print(f"{'SIMULATED' if dry else 'LIVE'}: {len(cells)} cells, {2*len(cells)} profile runs in {directory}")


if __name__ == "__main__":
    main()
