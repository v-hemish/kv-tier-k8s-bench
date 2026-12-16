import csv
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[2]
MATRIX = ROOT / "scripts/run_matrix.py"
PROFILE = ROOT / "scripts/profile_nsys.sh"


def run(*cmd):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True).stdout


def test_full_matrix_and_plots(tmp_path):
    path = tmp_path / "matrix_summary.json"
    run(sys.executable, MATRIX, "--dry-run", "--results-dir", tmp_path)
    data = json.loads(path.read_text())
    assert data["dry_run"] and len(data["cells"]) == 48
    assert len(data["maxima"]) == 24
    with path.with_suffix(".csv").open() as f:
        assert len(list(csv.DictReader(f))) == 96
    for cell in data["cells"]:
        assert {r["profile"] for r in cell["profiles"]} == {"rag_shared_prefix", "long_context_thrash"}
        for row in cell["profiles"]:
            passing = row["ttft_p99_ms"] <= 500 and row["tpot_p99_ms"] <= 50
            assert passing == row["p99_sla_compliant"]
            assert row["goodput_rps"] == (row["good_requests_per_second"] if passing else 0)
            assert 0 <= row["prefix_hit_rate"] <= 1
    for file in (tmp_path / data["run_id"]).glob("*/*.jsonl"):
        for line in file.read_text().splitlines():
            r = json.loads(line)
            assert r["prompt_tokens"] + r["completion_tokens"] <= 16384
    run(sys.executable, ROOT / "scripts/plot_results.py", "--input", path)
    expected = {"ttft_p99_by_concurrency", "goodput_slo_curve", "prefix_routing_hit_rate",
                "hicache_dram_tier_efficiency"}
    figures = list((tmp_path / "plots").glob("*.png"))
    assert {f.stem for f in figures} == expected
    for file in figures:
        with Image.open(file) as image:
            assert round(image.info["dpi"][0]) == 300
            image.verify()


def test_filters_and_resume(tmp_path):
    cmd = [sys.executable, MATRIX, "--results-dir", tmp_path]
    run(*cmd, "--dry-run", "--configs", "vllm-1x,sglang-hicache-1x", "--concurrency", "4",
        "--prefix-tokens", "8192", "--run-id", "check")
    path = tmp_path / "matrix_summary.json"
    original = path.read_bytes()
    assert len(json.loads(original)["cells"]) == 2
    run(*cmd, "--dry-run", "--resume", "check")
    assert path.read_bytes() == original
    with pytest.raises(subprocess.CalledProcessError):
        run(*cmd, "--resume", "check")


def test_nsys_commands(tmp_path):
    run("bash", "-n", PROFILE)
    output = run(PROFILE, "--dry-run", "--engine", "vllm", "--out", tmp_path / "trace")
    for part in ["--trace=cuda,nvtx,osrt", "--sample=none", "--cpuctxsw=none",
                 "--cuda-memory-usage=true", "cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum", "cuda_api_sum"]:
        assert part in output
    with pytest.raises(subprocess.CalledProcessError):
        run(PROFILE, "--dry-run", "--prefix-tokens", "16384")


def test_nsys_exact_bytes(tmp_path):
    out = tmp_path / "capture"
    with sqlite3.connect(out.with_suffix(".sqlite")) as db:
        db.execute("create table CUPTI_ACTIVITY_KIND_MEMCPY(copyKind,bytes,start,end)")
        db.execute("create table CUPTI_ACTIVITY_KIND_KERNEL(start,end)")
        db.execute("insert into CUPTI_ACTIVITY_KIND_KERNEL values(50,150),(90,200)")
        db.executemany("insert into CUPTI_ACTIVITY_KIND_MEMCPY values(?,?,?,?)",
                       [(2, 1000, 0, 100), (2, 2000, 100, 300), (1, 401, 300, 400)])
    run(sys.executable, ROOT / "scripts/nsys_capture.py", "summarize", out)
    with (tmp_path / "capture_mem_stats.csv").open() as f:
        d2h, h2d = csv.DictReader(f)
    assert d2h["total_bytes"] == "3000" and d2h["avg_latency_ns"] == "150.0"
    assert h2d["total_bytes"] == "401" and h2d["direction"] == "H2D"
    assert json.loads((tmp_path / "capture_overlap.json").read_text())["copy_kernel_overlap_ns"] == 150


def test_live_orchestration(monkeypatch, tmp_path):
    """Exercise the live path without a cluster, GPU, or sleep."""
    from scripts import run_matrix as matrix
    import httpx
    import respx

    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[0] != "make":
            path = Path(cmd[cmd.index("--output") + 1])
            path.with_suffix(".json").write_text(json.dumps(dict(
                ttft_ms={"p99": 510}, tpot_ms={"p99": 30}, p99_sla_compliant=False,
                error_rate=0, requests_per_second=2, sla_pass_ratio=.9,
                good_requests_per_second=1.8, good_output_tokens_per_second=180)))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(matrix.subprocess, "run", fake_run)
    monkeypatch.setattr(matrix.subprocess, "check_output", lambda cmd: b"manifest")
    monkeypatch.setattr(matrix.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(sys, "argv", ["run_matrix.py", "--configs", "2x-prefix-aware",
                                     "--concurrency", "8", "--prefix-tokens", "8192",
                                     "--results-dir", str(tmp_path)])
    counters = iter([1, 4, 4, 8, 4, 8, 7, 12])

    def query(request):
        expr = request.url.params["query"]
        assert 'namespace="kv-bench"' in expr
        value = next(counters) if "router_" in expr else .6
        return httpx.Response(200, json={"data": {"result": [{"value": [0, str(value)]}]}})

    with respx.mock() as mock:
        mock.get(matrix.HEALTH).respond(200)
        mock.get(matrix.PROM).mock(side_effect=query)
        matrix.main()
    assert calls[0][:2] == ["make", "deploy-sglang-2x-prefix"]
    assert len(calls) == 4
    assert calls[1][calls[1].index("--sessions") + 1] == "5"
    assert len({cmd[cmd.index("--seed") + 1] for cmd in calls[1:]}) == 3
    data = json.loads((tmp_path / "matrix_summary.json").read_text())
    assert not data["dry_run"]
    for r in data["cells"][0]["profiles"]:
        assert r["affinity_hit_rate"] == .75 and r["goodput_rps"] == 0
