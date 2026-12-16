#!/usr/bin/env python3
"""Render publication figures and refreshable Markdown tables from one matrix."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
STYLE = {"vllm-1x": ("vLLM · 1×", "#315BB4", "o"),
         "sglang-hicache-1x": ("HiCache · 1×", "#008372", "s"),
         "2x-round-robin": ("Round-robin · 2×", "#B85019", "^"),
         "2x-prefix-aware": ("Prefix-aware · 2×", "#8039AA", "D")}
plt.rcParams.update({"font.size": 10, "text.color": "#19273C", "axes.labelcolor": "#39465B",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#C4CCDA", "axes.titleweight": "bold",
                     "xtick.color": "#39465B", "ytick.color": "#39465B"})


def plot(rows, path, label, title, panels):
    fig, axes = plt.subplots(1, len(panels), figsize=(11, 4.9), squeeze=False)
    fig.subplots_adjust(left=.085, right=.97, bottom=.23, top=.73, wspace=.27)
    fig.text(.06, .91, title, fontsize=17, weight="bold")
    fig.text(.06, .84, label, color="#56647C")
    handles = {}
    for ax, (heading, metric, unit, prefix, configs) in zip(axes[0], panels):
        ax.set_title(heading, loc="left", fontsize=11, pad=12)
        ax.set_xlabel("Concurrent sessions")
        ax.set_ylabel(unit)
        ax.set_xticks([1, 4, 8, 16])
        ax.set_xlim(.5, 16.5)
        ax.grid(axis="y", color="#E2E7EF")
        ax.set_axisbelow(True)
        for config in configs:
            series = sorted((r["concurrency"], r[metric]) for r in rows
                            if r["config"] == config and r["prefix_tokens"] == prefix)
            if not any(y is not None for x, y in series):
                continue
            name, color, marker = STYLE[config]
            handles[name], = ax.plot(*zip(*series), marker=marker, color=color, lw=2.3, ms=6)
        if not ax.lines:
            ax.text(.5, .5, "No matching samples", ha="center", transform=ax.transAxes)
        if metric == "goodput_rps" and ax.lines and not any(
                y for line in ax.lines for y in line.get_ydata()):
            ax.text(.5, .5, "No passing cells", ha="center", transform=ax.transAxes)
            ax.set_ylim(0, 1)
        if metric == "ttft_p99_ms":
            handles["500 ms SLO"] = ax.axhline(500, color="#AE2346", linestyle="--", lw=1.5)
        if unit == "Percent":
            ax.set_ylim(0, 1.05)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        else:
            ax.set_ylim(bottom=0)
    if handles:
        fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=len(handles),
                   frameon=False, fontsize=9, bbox_to_anchor=(.5, .025))
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def tables(data, rows, path, tag):
    def fmt(value):
        return "—" if value is None else f"{value:.3f}"

    with path.open("w") as f:
        print(f"# {tag} · {data['run_id']}\n", file=f)
        print("|Config|Profile|Tokens|Max passing C|Peak good req/s|Peak good tok/s|\n"
              "|---|---|---:|---:|---:|---:|", file=f)
        for m in data["maxima"]:
            print(f"|{m['config']}|{m['profile']}|{m['prefix_tokens']}|{m['max_concurrency'] or '—'}|"
                  f"{fmt(m['max_goodput_rps'])}|{fmt(m['max_goodput_tps'])}|", file=f)
        print("\n|Config|Profile|Tokens|C|TTFT P99 ms|TPOT P99 ms|Good req/s|KV hit fraction|Affinity fraction|\n"
              "|---|---|---:|---:|---:|---:|---:|---:|---:|", file=f)
        for r in rows:
            print(f"|{r['config']}|{r['profile']}|{r['prefix_tokens']}|{r['concurrency']}|"
                  + "|".join(fmt(r[k]) for k in ("ttft_p99_ms", "tpot_p99_ms", "goodput_rps",
                                                 "prefix_hit_rate", "affinity_hit_rate")) + "|", file=f)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results/matrix_summary.json")
    parser.add_argument("--generate-sample-data", action="store_true")
    args = parser.parse_args()
    if not args.input.exists() and args.generate_sample_data:
        subprocess.run([sys.executable, str(ROOT / "scripts/run_matrix.py"), "--dry-run",
                        "--results-dir", str(args.input.parent)], check=True)
    data = json.loads(args.input.read_text())
    rows = [r for c in data["cells"] for r in c["profiles"]]
    out = args.input.parent / "plots"
    out.mkdir(parents=True, exist_ok=True)
    tag = "[DRY-RUN / SIMULATED BASELINE]" if data["dry_run"] else "[LIVE]"
    tables(data, rows, out.parent / "benchmark_tables.md", tag)
    thrash = [r for r in rows if r["profile"] == "long_context_thrash"]
    rag = [r for r in rows if r["profile"] == "rag_shared_prefix"]
    label = tag + "    /    Growing history    /    Four turns per session"
    plot(thrash, out / "ttft_p99_by_concurrency.png", label, "Time to first token at P99",
         [(name, "ttft_p99_ms", "Milliseconds", p, STYLE)
          for name, p in (("8K  ·  8,192 tokens", 8192), ("16K bucket  ·  15,360 tokens", 15360))])
    plot(thrash, out / "goodput_slo_curve.png", label + "    /    P99 limits of 500 ms and 50 ms",
         "Goodput under both latency limits",
         [(f"{p:,} prefix tokens", "goodput_rps", "Passing requests / s", p, STYLE) for p in (2048, 8192, 15360)])
    dual = list(STYLE)[2:]
    plot(rag, out / "prefix_routing_hit_rate.png", tag + "    /    Shared context    /    8,192 prefix tokens",
         "Cache reuse and routing affinity",
         [("Engine prefix cache hits", "prefix_hit_rate", "Percent", 8192, dual),
          ("Router affinity hits", "affinity_hit_rate", "Percent", 8192, dual)])
    plot(thrash, out / "hicache_dram_tier_efficiency.png", label + "    /    8,192 prefix tokens",
         "KV cache occupancy by memory tier",
         [("Device memory", "kv_occupancy", "Percent", 8192, STYLE),
          ("Host HiCache", "hicache_utilization", "Percent", 8192, list(STYLE)[1:])])
    print(f"{tag} 4 figures at 300 DPI in {out}")


if __name__ == "__main__":
    main()
