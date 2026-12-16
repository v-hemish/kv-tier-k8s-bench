"""Launch an isolated engine in the profiled process tree or analyze its export."""
import csv
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
import time

import httpx


def capture(engine, concurrency, prefix, out):
    model = "Qwen/Qwen3-8B-AWQ"
    if engine == "vllm":
        args = ["vllm.entrypoints.openai.api_server", "--model", model, "--gpu-memory-utilization",
                "0.85", "--max-model-len", "16384", "--enable-prefix-caching"]
    else:
        args = ["sglang.launch_server", "--model-path", model, "--enable-hierarchical-cache",
                "--hicache-size", "10", "--hicache-write-policy", "write_through_selective",
                "--hicache-io-backend", "kernel", "--mem-fraction-static", "0.85",
                "--context-length", "16384", "--enable-metrics"]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 18000))
    server = subprocess.Popen([os.getenv("ENGINE_PYTHON", "python3"), "-m", *args,
                               "--host", "127.0.0.1", "--port", "18000"])
    url = "http://127.0.0.1:18000"
    try:
        deadline = time.monotonic() + 900
        with httpx.Client(trust_env=False, timeout=3) as client:
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError("Engine exited before readiness. Check ENGINE_PYTHON and GPU memory.")
                try:
                    if client.get(url + "/health").is_success:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(2)
            else:
                raise TimeoutError("Engine failed to become ready")
        subprocess.run([sys.executable, "-m", "workloads.generator", "--base-url", url + "/v1",
                        "--profile", "long_context_thrash", "--turns", "4", "--concurrency", concurrency,
                        "--num-shared-prefixes", concurrency, "--prefix-tokens", prefix, "--max-tokens", "128",
                        "--output", out + "_workload"], check=True)
    finally:
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


def overlap(db):
    """Union of copy/kernel overlap intervals on the single dedicated GPU."""
    tables = {r[0] for r in db.execute("select name from sqlite_master")}
    stats = {"memcpy_async_calls": None, "copy_kernel_overlap_ns": None}
    if {"CUPTI_ACTIVITY_KIND_RUNTIME", "StringIds"} <= tables:
        stats["memcpy_async_calls"] = db.execute(
            "select count(*) from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s "
            "on r.nameId=s.id where s.value like 'cudaMemcpyAsync%'").fetchone()[0]
    if "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
        intervals = db.execute(
            "select start,end,0 from CUPTI_ACTIVITY_KIND_MEMCPY where copyKind in (1,2) "
            "union all select start,end,1 from CUPTI_ACTIVITY_KIND_KERNEL order by 1")
        until = [0, 0]
        total = 0
        for start, end, kind in intervals:
            previous = min(until)
            until[kind] = max(end, until[kind])
            total += max(0, min(until) - max(start, previous))
        stats["copy_kernel_overlap_ns"] = total
    return stats


def summarize(out):
    # Use exact bytes and nanoseconds from the SQLite export created by nsys stats.
    with sqlite3.connect(Path(out + ".sqlite").as_uri() + "?mode=ro", uri=True) as db:
        columns = {r[1] for r in db.execute("pragma table_info(CUPTI_ACTIVITY_KIND_MEMCPY)")}
        if not columns:
            raise RuntimeError("Trace has no CUDA memcpy activities")
        Path(out + "_overlap.json").write_text(json.dumps(overlap(db), indent=2) + "\n")
        count = "sum(max(1,coalesce(copyCount,1)))" if "copyCount" in columns else "count(*)"
        with open(out + "_mem_stats.csv", "w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["direction", "count", "total_bytes", "total_mib", "total_ns",
                             "avg_latency_ns", "effective_gb_s"])
            for kind, direction in ((2, "D2H"), (1, "H2D")):
                n, size, ns = db.execute(
                    f"select {count}, sum(bytes), sum(end-start) from CUPTI_ACTIVITY_KIND_MEMCPY "
                    "where copyKind=?", (kind,)).fetchone()
                writer.writerow([direction, n or 0, size or 0, (size or 0)/2**20, ns or 0,
                                 ns/n if n else None, size/ns if ns else None])
    print(out + "_mem_stats.csv")


if __name__ == "__main__":
    if sys.argv[1] == "summarize":
        summarize(sys.argv[2])
    else:
        capture(*sys.argv[1:])
