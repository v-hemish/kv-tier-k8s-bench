import asyncio
import csv
import json
from types import SimpleNamespace

import httpx
import pytest
import respx

from workloads import generator
from workloads.prompts import conversation

SSE = """: heartbeat

data: {"choices":[{"delta":{"role":"assistant","content":""}}]}

data: {"choices":[{"delta":{"reasoning_content":"a"}}]}

data: {"choices":[{"delta":{"content":"b"}}]}

data: {"choices":[],"usage":{"prompt_tokens":120,"completion_tokens":3}}

data: [DONE]

"""


def args(**overrides):
    data = dict(profile="rag_shared_prefix", config={}, prefix_tokens=2048, sessions=4,
                turns=2, max_tokens=256, max_model_len=16384, seed=42, concurrency=2,
                num_shared_prefixes=2, warmup=0, dry_run=False, model="Qwen/Qwen3-8B-AWQ",
                base_url="http://localhost:8000/v1")
    return SimpleNamespace(**(data | overrides))


@pytest.mark.asyncio
async def test_sse_timing(monkeypatch):
    times = iter([0, 499_000_000, 599_000_000, 610_000_000])
    monkeypatch.setattr(generator, "perf_counter_ns", lambda: next(times))
    with respx.mock() as mock:
        route = mock.post(args().base_url + "/chat/completions").respond(
            text=SSE, headers={"X-Routed-Backend": "pod1", "X-Prefix-Affinity": "hit"})
        async with httpx.AsyncClient() as client:
            row = await generator.request(client, args(), 0, 0, next(conversation(args(), 0)))
        payload = json.loads(route.calls[0].request.content)
        assert payload["stream"] and payload["stream_options"]["include_usage"]
    assert row["ttft_ms"] == 499 and row["tpot_ms"] == 50
    assert row["itl_ms_list"] == [100] and row["e2e_ms"] == 610
    assert row["routed_backend"] == "pod1" and row["prefix_affinity"] == "hit"
    assert row["sla_compliant"] and row["prompt_tokens"] == 120


@pytest.mark.asyncio
async def test_incomplete_stream():
    with pytest.raises(ValueError, match="Incomplete"):
        await generator.parse_sse(httpx.Response(200, text=SSE.split("data: [DONE]")[0]))


@pytest.mark.asyncio
async def test_concurrency_and_warmup():
    active = peak = 0

    async def reply(request):
        nonlocal active, peak
        active += 1
        peak = max(active, peak)
        await asyncio.sleep(0.01)
        active -= 1
        return httpx.Response(200, text=SSE)

    with respx.mock() as mock:
        route = mock.post(args().base_url + "/chat/completions").mock(side_effect=reply)
        summary, rows = await generator.run(args(warmup=1))
        assert route.call_count == 9 and peak == 2
        assert summary["requests"] == len(rows) == 8
        assert summary["error_rate"] == 0


@pytest.mark.asyncio
async def test_http_error():
    with respx.mock() as mock:
        mock.post(args().base_url + "/chat/completions").respond(503)
        summary, rows = await generator.run(args(sessions=1, turns=1))
    assert rows[0]["status_code"] == 503
    assert summary["error_rate"] == 1 and summary["ttft_ms"]["p99"] is None


def test_prefix_and_history():
    first, second = conversation(args(), 0)
    assert first[3] == second[3][:2]
    assert [m["role"] for m in second[3]] == ["system", "user", "assistant", "user"]
    assert first == next(conversation(args(), 0))
    assert first[3][0] == next(conversation(args(), 2))[3][0]
    assert first[3][0] != next(conversation(args(), 1))[3][0]
    assert second[2] > first[2]


@pytest.mark.parametrize("size", [2048, 8192, 16384])
def test_dry_run(tmp_path, size):
    path = tmp_path / "sample"
    assert generator.main(["--dry-run", "--prefix-tokens", str(size), "--output", str(path)]) == 0
    summary = json.loads(path.with_suffix(".json").read_text())
    assert summary["dry_run"] and summary["requests"] == 16
    with path.with_suffix(".csv").open() as file:
        assert len(list(csv.DictReader(file))) == 16
    rows = list(map(json.loads, path.with_suffix(".jsonl").read_text().splitlines()))
    assert all(r["prompt_tokens"] + 256 <= 16384 for r in rows)
    assert rows[0]["prefix_tokens"] == min(size, 15360)


def test_impossible_budget():
    with pytest.raises(SystemExit):
        generator.main(["--dry-run", "--max-model-len", "256"])
