"""Latency in milliseconds, throughput measured over the entire timed run."""
import numpy as np


def compliant(ttft_ms, tpot_ms):
    return ttft_ms <= 500.0 and tpot_ms <= 50.0


def latency(start, arrivals, end, tokens):
    if not arrivals or tokens < 1:
        raise ValueError("No generated tokens")
    ttft = (arrivals[0] - start) / 1e6
    tpot = (arrivals[-1] - arrivals[0]) / 1e6 / (tokens - 1) if tokens > 1 else 0.0
    # SSE can coalesce tokens. ITL samples reflect observable chunk gaps.
    gaps = [(b - a) / 1e6 for a, b in zip(arrivals, arrivals[1:])]
    return dict(ttft_ms=ttft, tpot_ms=tpot, itl_ms_list=gaps,
                itl_ms=sum(gaps) / len(gaps) if gaps else 0.0,
                e2e_ms=(end - start) / 1e6, sla_compliant=compliant(ttft, tpot))


def summarize(rows, seconds):
    ok = [r for r in rows if not r["error"]]
    good = [r for r in ok if r["sla_compliant"]]
    result = dict(requests=len(rows), wall_time_s=seconds,
                  error_rate=1 - len(ok) / len(rows), sla_pass_ratio=len(good) / len(rows),
                  requests_per_second=len(ok) / seconds,
                  output_tokens_per_second=sum(r["completion_tokens"] for r in ok) / seconds,
                  good_requests_per_second=len(good) / seconds,
                  good_output_tokens_per_second=sum(r["completion_tokens"] for r in good) / seconds)
    for metric in ("ttft_ms", "tpot_ms", "itl_ms", "e2e_ms"):
        values = ([gap for r in ok for gap in r["itl_ms_list"]] if metric == "itl_ms"
                  else [r[metric] for r in ok])
        result[metric] = {f"p{p}": float(np.percentile(values, p)) if values else None
                          for p in (50, 95, 99)}
    result["p99_sla_compliant"] = len(ok) == len(rows) and compliant(
        result["ttft_ms"]["p99"], result["tpot_ms"]["p99"])
    return result
