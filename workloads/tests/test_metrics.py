import pytest
from workloads.metrics import compliant, latency, summarize


@pytest.mark.parametrize("ttft,tpot,good", [(499, 50, True), (500, 50, True),
                                            (501, 49, False), (500, 50.01, False)])
def test_sla(ttft, tpot, good):
    assert compliant(ttft, tpot) is good


def test_single_token():
    result = latency(0, [1000000], 2000000, 1)
    assert result["tpot_ms"] == 0
    assert not result["itl_ms_list"]


def test_goodput():
    row = dict(**latency(0, [1, 2], 3, 2), completion_tokens=2, error=None)
    result = summarize([row, dict(row, error="timeout", sla_compliant=False)], 2)
    assert result["good_requests_per_second"] == 0.5
    assert result["good_output_tokens_per_second"] == 1
    assert result["sla_pass_ratio"] == result["error_rate"] == 0.5
    assert not result["p99_sla_compliant"]
