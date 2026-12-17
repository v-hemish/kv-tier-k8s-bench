[← Back to README](README.md) · [Release v1.0.0](https://github.com/v-hemish/kv-tier-k8s-bench/releases/tag/v1.0.0)

# KV cache tiering and prefix routing on Igris

**[LIVE] Run `live-igris-91daa25`**: 40 deployment cells, 80 profile runs and 2,320 streamed requests with zero request errors. Measured on one RTX 5070 Ti 16 GB under WSL2 on 2026-12-16, plus a Nsight Systems capture of single-replica SGLang HiCache. Each table below comes from `results/matrix_summary.json` (identical to `results/live-igris-91daa25/matrix_summary.json`), `results/benchmark_tables.md` and `results/nsys/sglang-hicache_c8_p8192_*`. Figures are in [`docs/figures/`](docs/figures/), copied from `results/plots/`.

**Contents**

1. [Executive summary](#executive-summary)
2. [Method and reproducibility](#method-and-reproducibility) · [Deployment tuning](#deployment-tuning-that-made-the-live-run-possible) · [Telemetry](#telemetry-in-run-active-windows-not-post-run-idle-gauges)
3. [Goodput and SLA pass/fail curves](#goodput-and-sla-passfail-curves)
4. [Single engine: vLLM vs SGLang HiCache](#single-engine-vllm-vs-sglang-hicache)
5. [Two-replica routing A/B](#two-replica-routing-ab)
6. [PCIe profiling and cudaMemcpyAsync](#pcie-profiling-and-cudamemcpyasync)
7. [Refresh and decision criteria](#refresh-and-decision-criteria)

## Executive summary

- **Prefix-aware routing gives engines about +25 percentage points of prefix-cache hits.** With two time-sliced SGLang replicas and one session (C=1), it raised engine prefix-cache hits from 44.6–49.9% to 70.9–74.9% across all four workload slices. With growing histories at 2,048 tokens it held +22 to +27 points up to C=8.
- **Prefix-aware routing gives the only two-replica SLA pass beyond C=1.** At shared 2,048-token context and C=4, P99 TTFT fell from 880 ms to 449 ms (−49%) and the cell passed both latency gates. Peak qualifying Goodput rose from 0.306 to 1.189 req/s (3.9×). At 8,192 tokens and C=4, P99 TTFT fell from 3,809 ms to 1,798 ms (−53%) and throughput rose 35%.
- **HiCache helps above the device KV boundary.** Four growing 15,360-token sessions need about 61k tokens of KV, more than SGLang's 48.5k-token device pool. This is an engine-against-engine result, not HiCache on vs off. In that cell SGLang HiCache kept 19.7% prefix hits against 0.0% for vLLM and served 60% more requests/s (0.364 vs 0.227). With shared 15,360-token context at C=16 it was 40% faster (3.646 vs 2.609 req/s) with lower P99 TPOT (28.1 vs 40.6 ms).
- **vLLM is the best short-context server.** At shared 2,048 tokens it passed both gates up to C=16 with 8.94 qualifying req/s and 1,144 output tok/s. SGLang HiCache passed only at C=1 because its P99 TTFT was 555–630 ms at C≥4.
- **No configuration meets P99 TTFT ≤ 500 ms at 8,192 tokens or more.** Cold prefill ran at about 4.5–5.1k tokens/s, so a session's first turn takes about 1.7 s at 8,192 tokens and 3.5 s at 15,360. That first turn falls inside every P99, which is why so many cells show exactly 75% of requests passing.
- **Nsight: HiCache backup traffic runs over `cudaMemcpyAsync`; reloads do not.** During the workload SGLang issued 66,387 device-to-host copies totalling 4.78 GB, at 26.4 GB/s effective and 2.73 µs mean per copy. Host-to-device memcpy during the workload was only 2.4 MB. With `--hicache-io-backend kernel`, reloads run as the `hicache_transfer_per_layer` kernel: 180 launches, 150.8 ms in total.

| Headline (live) | Value |
|---|---|
| Coverage | 40 cells · 80 profiles · 2,320 requests · 0 errors |
| Prefix-aware vs round-robin engine hit rate, C=1 | +25.0 to +26.3 pp |
| Prefix-aware vs round-robin, shared 2k C=4 | P99 TTFT 880 → 449 ms · Goodput 0.306 → 1.189 req/s |
| HiCache vs vLLM, growing 15,360 tokens, C=4 | 19.7% vs 0.0% hits · 0.364 vs 0.227 req/s (+60%) |
| Best single-GPU Goodput | vLLM, shared 2k, C=16: 8.94 req/s, 1,143.9 tok/s, P99 TTFT 481 ms, P99 TPOT 13.3 ms |
| HiCache D2H `cudaMemcpyAsync` (workload window) | 66,387 copies · 4.78 GB · 26.4 GB/s · 2.73 µs mean |

## Method and reproducibility

| Item | Specification |
|---|---|
| Host | Igris: GeForce RTX 5070 Ti 16,303 MiB (sm_120, PCIe 5.0 ×16 max link), Windows driver 617.42, WSL2 kernel 6.18.58.1, 23 GiB WSL2 RAM, 16 logical CPUs |
| Model | Qwen/Qwen3-8B-AWQ, tensor parallelism 1 |
| Images | vLLM `vllm/vllm-openai@sha256:626d4b15…`, SGLang `lmsysorg/sglang@sha256:02dea624…`, router `kv-tier-router:91daa25` |
| Code | Commit `91daa25`. The run was started 2026-12-16 16:35, resumed with `--resume live-igris-91daa25`, and enriched at 19:05 |
| Grid | C ∈ {1, 4, 8, 16}. Single-engine configs: P ∈ {2,048, 8,192, 15,360}, 24 cells. Two-replica configs: P ∈ {2,048, 8,192}, 16 cells, because the 10,240-token cap rules out the 15,360 bucket |
| Profiles | `rag_shared_prefix` (one shared context) and `long_context_thrash` (independent growing histories). Four turns, 128 output tokens, 4×C requests per profile |
| Warmup and seeds | Five unmeasured requests per cell. Seeds rotate per cell and profile, so prefixes are never reused across cells |
| SLA gate | Request passes at TTFT ≤ 500 ms and TPOT ≤ 50 ms. A cell's Goodput counts only if P99 TTFT ≤ 500 ms, P99 TPOT ≤ 50 ms and no request failed |

> [!WARNING]
> **Engine pods persisted across cells.** A `helm upgrade` with unchanged values does not restart the pod, so each configuration used a single engine pod for all of its cells (see each cell's `pods.txt`). Seed rotation keeps cache hits within a cell. However, the device and host pools keep stale entries from earlier cells. This is why the HiCache host-tier column reads 93–100% even for small working sets. Treat that column as cumulative pool occupancy, not the cell's own working set.

### Deployment tuning that made the live run possible

> [!NOTE]
> **Single-replica SGLang: 2 GiB host reserve.** Before sizing HiCache, the pinned SGLang image keeps 10 GiB of host RAM free (`HICACHE_HOST_MEMORY_RESERVE_BYTES`), which exceeds the whole pod limit. The chart lowers this to 2 GiB in the container before launch (`hostReserveGiB: 2`). The cgroup availability check still runs. The matrix passed `HICACHE_GIB=10`, so `--hicache-size 10` allocated 67,817 tokens = 10.0 GB (9.31 GiB) of pinned host KV inside a **17 GiB** pod limit (10 + `hostOverheadGiB: 7`). `values-sglang-hicache.yaml` now records these measured settings. The pod's RLIMIT_MEMLOCK of 64 MiB means the buffer stays pinned but not locked, and SGLang logs a warning at startup.

> [!NOTE]
> **Two replicas: FP8 KV with a 10,240-token cap (`91daa25`).** SGLang sizes `--mem-fraction-static` from the memory free at each ordered start, so engine-1 saw what engine-0 left behind. Each engine therefore runs with `--mem-fraction-static 0.88` but a hard `--max-total-tokens 10240` and `--kv-cache-dtype fp8_e4m3`. At 72 KiB per token that bounds each pool to 720 MiB. Triton attention replaces FlashInfer, saving a 512 MiB workspace per replica. CUDA graphs are disabled, with `--chunked-prefill-size 512`, `--max-running-requests 4` and context 10,240. Each 9 GiB pod holds a 2 GB HiCache pool (2 + 7 GiB). These settings make P99 TPOT about 25–30 ms at C=1, against 8–10 ms for one engine. Compare two-replica rows with each other, not with single-engine rows.

### Telemetry: in-run active windows, not post-run idle gauges

The runner snapshots Prometheus 6 s before and after each profile. Gauges read after the run describe an idle engine. All 80 post-run `kv_occupancy` snapshots read 0. The SGLang `cache_hit_rate` gauge differed from the true counter ratio by 33.7 points on average and by up to 97.4 points.

`results/live-igris-91daa25/scrapes.py` fetched the raw series for the whole run window from Prometheus in one range query: 24 series covering SGLang `cached_tokens_total`, `prompt_tokens_total`, `token_usage` and HiCache host used/total tokens, plus vLLM `kv_cache_usage_perc` and `prefix_cache_{hits,queries}_total`. `enrich.py` then recomputed each profile from that data:

- **Prefix hit rate:** counter deltas over the profile's wall-clock window (from 7 s before to 6 s after). For SGLang that is `cached_tokens / prompt_tokens`; for vLLM, `hits / queries`.
- **KV occupancy and HiCache utilization:** peak gauge values inside the active window.

**Verification:** all 80 profiles carry `hit_rate_source = counter_delta` and active-window KV samples; none are missing and none had request errors. The original snapshot values are kept as `snapshot_*` fields. vLLM's hit rate was already a counter delta and is unchanged.

## Goodput and SLA pass/fail curves

Peak qualifying Goodput and the highest concurrency that passes the P99 gate:

| Configuration | Workload | Prefix tokens | Max passing C | Peak goodput req/s | Peak goodput output tok/s |
|---|---|---:|---:|---:|---:|
| vLLM 1× | shared | 2,048 | 16 | 8.936 | 1,143.9 |
| vLLM 1× | growing | 2,048 | none | 0 | 0 |
| SGLang HiCache 1× | shared | 2,048 | 1 | 0.915 | 117.1 |
| SGLang HiCache 1× | growing | 2,048 | 1 | 0.876 | 112.1 |
| SGLang 2× round-robin | shared | 2,048 | 1 | 0.306 | 39.2 |
| SGLang 2× round-robin | growing | 2,048 | 1 | 0.307 | 39.3 |
| SGLang 2× prefix-aware | shared | 2,048 | 4 | 1.189 | 152.2 |
| SGLang 2× prefix-aware | growing | 2,048 | 1 | 0.306 | 39.2 |
| Every configuration | both | 8,192 and 15,360 | none | 0 | 0 |

![SLA-qualifying Goodput by concurrency, growing history, live run](docs/figures/goodput_slo_curve.png)

*Growing history only. With a shared context, vLLM's pass up to C=16 at 2,048 tokens appears in the tables below.*

Each curve cell below shows: verdict · P99 TTFT / P99 TPOT · share of requests meeting both per-request limits.

**Shared context, 2,048 tokens**

| Configuration | C=1 | C=4 | C=8 | C=16 |
|---|---:|---:|---:|---:|
| vLLM 1× | fail · 522 / 8.0 ms · 75% | PASS · 409 / 9.1 ms · 100% | PASS · 426 / 10.5 ms · 100% | PASS · 481 / 13.3 ms · 100% |
| SGLang HiCache 1× | PASS · 394 / 7.9 ms · 100% | fail · 571 / 8.1 ms · 75% | fail · 555 / 8.6 ms · 75% | fail · 630 / 20.5 ms · 83% |
| SGLang 2× round-robin | PASS · 427 / 27.4 ms · 100% | fail · 880 / 29.1 ms · 75% | fail · 2,730 / 31.3 ms · 59% | fail · 5,471 / 31.1 ms · 0% |
| SGLang 2× prefix-aware | PASS · 420 / 25.7 ms · 100% | PASS · 449 / 29.2 ms · 100% | fail · 913 / 29.2 ms · 75% | fail · 4,887 / 31.1 ms · 0% |

**Growing history, 2,048 tokens**

| Configuration | C=1 | C=4 | C=8 | C=16 |
|---|---:|---:|---:|---:|
| vLLM 1× | fail · 523 / 8.0 ms · 75% | fail · 1,637 / 14.2 ms · 75% | fail · 3,086 / 26.1 ms · 75% | fail · 5,970 / 61.6 ms · 48% |
| SGLang HiCache 1× | PASS · 408 / 7.9 ms · 100% | fail · 1,530 / 14.6 ms · 75% | fail · 2,940 / 26.7 ms · 75% | fail · 5,837 / 58.6 ms · 17% |
| SGLang 2× round-robin | PASS · 450 / 26.0 ms · 100% | fail · 1,662 / 39.9 ms · 50% | fail · 5,459 / 47.2 ms · 12% | fail · 15,044 / 48.5 ms · 0% |
| SGLang 2× prefix-aware | PASS · 411 / 26.9 ms · 100% | fail · 3,086 / 32.9 ms · 75% | fail · 4,984 / 45.9 ms · 44% | fail · 14,983 / 49.6 ms · 0% |

**Shared context, 8,192 and 15,360 tokens**

| Configuration | P | C=1 | C=4 | C=8 | C=16 |
|---|---:|---:|---:|---:|---:|
| vLLM 1× | 8,192 | fail · 1,716 / 9.1 ms · 75% | fail · 1,764 / 12.4 ms · 75% | fail · 1,879 / 17.1 ms · 75% | fail · 1,904 / 26.8 ms · 75% |
| SGLang HiCache 1× | 8,192 | fail · 1,837 / 9.9 ms · 75% | fail · 1,804 / 10.0 ms · 75% | fail · 1,904 / 12.4 ms · 75% | fail · 1,900 / 23.1 ms · 75% |
| SGLang 2× round-robin | 8,192 | fail · 1,788 / 25.4 ms · 50% | fail · 3,809 / 34.9 ms · 75% | fail · 3,852 / 27.7 ms · 75% | fail · 7,662 / 31.5 ms · 0% |
| SGLang 2× prefix-aware | 8,192 | fail · 1,746 / 24.2 ms · 75% | fail · 1,798 / 26.8 ms · 75% | fail · 3,856 / 29.5 ms · 75% | fail · 7,595 / 33.6 ms · 0% |
| vLLM 1× | 15,360 | fail · 3,319 / 10.4 ms · 75% | fail · 3,700 / 16.4 ms · 75% | fail · 3,521 / 25.2 ms · 75% | fail · 3,776 / 40.6 ms · 58% |
| SGLang HiCache 1× | 15,360 | fail · 3,484 / 11.6 ms · 75% | fail · 4,108 / 13.0 ms · 75% | fail · 4,055 / 15.0 ms · 75% | fail · 4,287 / 28.1 ms · 75% |

**Growing history, 8,192 and 15,360 tokens**

| Configuration | P | C=1 | C=4 | C=8 | C=16 |
|---|---:|---:|---:|---:|---:|
| vLLM 1× | 8,192 | fail · 1,814 / 9.1 ms · 75% | fail · 6,516 / 46.1 ms · 75% | fail · 15,190 / 67.4 ms · 0% | fail · 30,894 / 67.7 ms · 0% |
| SGLang HiCache 1× | 8,192 | fail · 1,699 / 10.0 ms · 75% | fail · 6,338 / 46.7 ms · 75% | fail · 15,368 / 67.7 ms · 0% | fail · 34,822 / 71.2 ms · 0% |
| SGLang 2× round-robin | 8,192 | fail · 1,823 / 27.1 ms · 50% | fail · 12,286 / 29.8 ms · 0% | fail · 27,102 / 30.7 ms · 0% | fail · 55,712 / 32.3 ms · 0% |
| SGLang 2× prefix-aware | 8,192 | fail · 1,723 / 29.7 ms · 75% | fail · 17,433 / 29.2 ms · 0% | fail · 26,223 / 32.1 ms · 0% | fail · 56,491 / 31.7 ms · 0% |
| vLLM 1× | 15,360 | fail · 3,517 / 10.4 ms · 75% | fail · 15,263 / 41.9 ms · 0% | fail · 32,283 / 41.9 ms · 0% | fail · 67,439 / 41.8 ms · 0% |
| SGLang HiCache 1× | 15,360 | fail · 3,508 / 12.0 ms · 75% | fail · 15,430 / 64.8 ms · 0% | fail · 34,394 / 71.7 ms · 0% | fail · 69,624 / 72.2 ms · 0% |

![P99 time to first token by concurrency, growing history, 8,192 and 15,360 prefix tokens, live run](docs/figures/ttft_p99_by_concurrency.png)

**Reading the curves.** The repeated 75% is the first turn of each four-turn session: cold prefill exceeds 500 ms, while warm turns pass. At 8,192 tokens and above the cold turn alone takes 1.7–3.5 s, so the aggregate P99 gate cannot pass however well the cache works. A useful next gate would set separate cold-prefill and warm-turn TTFT SLOs. With growing histories at 8,192 tokens and C≥8, queueing behind long prefills pushes P99 TTFT to 15–70 s for every configuration.

## Single engine: vLLM vs SGLang HiCache

This is an engine-against-engine comparison: SGLang with HiCache against vLLM with device-only prefix caching. It is not HiCache on against HiCache off. Hit rates are counter deltas from the active window. The host-tier column is cumulative occupancy (see Method).

| Workload | Prefix | C | vLLM hit | HiCache hit | vLLM P99 TTFT ms | HiCache P99 TTFT ms | vLLM P99 TPOT ms | HiCache P99 TPOT ms | vLLM req/s | HiCache req/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| shared | 2,048 | 16 | 96.2% | 97.4% | 481 | 630 | 13.3 | 20.5 | 8.936 | 6.437 |
| shared | 8,192 | 8 | 96.3% | 96.6% | 1,879 | 1,904 | 17.1 | 12.4 | 3.018 | 4.099 |
| shared | 8,192 | 16 | 97.9% | 98.2% | 1,904 | 1,900 | 26.8 | 23.1 | 4.124 | 4.994 |
| shared | 15,360 | 8 | 96.6% | 96.5% | 3,521 | 4,055 | 25.2 | 15.0 | 1.955 | 2.868 |
| shared | 15,360 | 16 | 98.1% | 98.2% | 3,776 | 4,287 | 40.6 | 28.1 | 2.609 | 3.646 |
| growing | 2,048 | 16 | 48.8% | 70.9% | 5,970 | 5,837 | 61.6 | 58.6 | 2.694 | 3.137 |
| growing | 8,192 | 4 | 73.5% | 73.8% | 6,516 | 6,338 | 46.1 | 46.7 | 1.087 | 1.064 |
| growing | 8,192 | 8 | 0.0% | 14.1% | 15,190 | 15,368 | 67.4 | 67.7 | 0.459 | 0.525 |
| growing | 15,360 | 4 | 0.0% | 19.7% | 15,263 | 15,430 | 41.9 | 64.8 | 0.227 | 0.364 |
| growing | 15,360 | 8 | 0.0% | 0.1% | 32,283 | 34,394 | 41.9 | 71.7 | 0.227 | 0.235 |

![Device and host HiCache KV occupancy, growing history, 8,192 prefix tokens, live run](docs/figures/hicache_dram_tier_efficiency.png)

*The host-tier values are cumulative occupancy, not the cell's working set (see Method).*

SGLang's device KV pool holds 48,496–48,569 tokens (FP16, about 6.7 GB); vLLM's pool size was not captured. With growing histories, the working set crosses this boundary between C=4 and C=8 at 8,192 tokens, and between C=1 and C=4 at 15,360 tokens. At that boundary vLLM's hits fall to zero. HiCache keeps 14–20% of hits by reloading pages from its 10 GB (67,817-token) host pool, and serves 14–60% more requests/s. Device plus host capacity (about 116k tokens) would hold the roughly 72k-token working set at 8,192 × C=8. However, the host pool was already 98–100% occupied by stale pages from earlier cells, which likely caps the gain. At C=16 the working set exceeds both tiers, and both engines thrash. SGLang's P99 TPOT is higher in thrashing cells (65–72 ms against 42–68 ms), which is consistent with reload and write-through traffic competing with decode. With a shared context both engines reach 96–98% hits. Here SGLang has lower TPOT and 21–40% higher throughput at C=16 for 8,192 and 15,360 tokens, while vLLM leads at 2,048 tokens.

## Two-replica routing A/B

![Engine prefix-cache hits and router affinity, prefix-aware vs round-robin, shared 8,192-token context, live run](docs/figures/prefix_routing_hit_rate.png)

Both policies used the same two time-sliced SGLang engines. Only the router's `ROUTING_STRATEGY` differed.

| Workload | Prefix | C | Engine hit RR | Engine hit PA | Δ pp | Router affinity PA | P99 TTFT RR ms | P99 TTFT PA ms | Req/s RR | Req/s PA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| shared | 2,048 | 1 | 49.7% | 74.7% | +25.0 | 75.0% | 427 | 420 | 0.306 | 0.331 |
| shared | 2,048 | 4 | 86.1% | 92.9% | +6.8 | 75.0% | 880 | 449 | 1.098 | 1.189 |
| shared | 2,048 | 8 | 92.3% | 92.9% | +0.5 | 37.5% | 2,730 | 913 | 2.014 | 2.198 |
| shared | 2,048 | 16 | 95.4% | 95.9% | +0.5 | 37.5% | 5,471 | 4,887 | 2.270 | 2.254 |
| shared | 8,192 | 1 | 49.9% | 74.9% | +25.0 | 75.0% | 1,788 | 1,746 | 0.250 | 0.285 |
| shared | 8,192 | 4 | 87.2% | 93.5% | +6.3 | 75.0% | 3,809 | 1,798 | 0.834 | 1.123 |
| shared | 8,192 | 8 | 93.4% | 93.5% | +0.1 | 37.5% | 3,852 | 3,856 | 1.809 | 1.763 |
| shared | 8,192 | 16 | 96.5% | 96.6% | +0.2 | 37.5% | 7,662 | 7,595 | 2.001 | 2.004 |
| growing | 2,048 | 1 | 44.6% | 70.9% | +26.3 | 75.0% | 450 | 411 | 0.307 | 0.306 |
| growing | 2,048 | 4 | 48.8% | 70.9% | +22.1 | 75.0% | 1,662 | 3,086 | 0.915 | 0.992 |
| growing | 2,048 | 8 | 31.8% | 58.5% | +26.7 | 65.6% | 5,459 | 4,984 | 1.136 | 1.340 |
| growing | 2,048 | 16 | 2.4% | 1.0% | −1.4 | 70.3% | 15,044 | 14,983 | 1.014 | 1.024 |
| growing | 8,192 | 1 | 48.4% | 73.8% | +25.4 | 75.0% | 1,823 | 1,723 | 0.244 | 0.275 |
| growing | 8,192 | 4–16 | 0.1% | 0.1% | ≈0 | 47–75% | 12,286–55,712 | 17,433–56,491 | 0.284–0.286 | 0.207–0.283 |

- **Why +25 points at C=1.** A four-turn session has at most 75% reusable turns. Round-robin alternates turns between the two engines, so about half of those turns land on an engine that has never seen the prefix. Prefix-aware routing sends every turn to the same engine and reaches the ideal 75%.
- **Shared context.** The gain shrinks as C grows, because round-robin warms both engines quickly. At C≥8 the per-pod in-flight limit of 4 sends overflow requests to the other engine, which cuts router affinity to 37.5%.
- **Growing history at 8,192 tokens, C≥4.** One 8k session nearly fills a 10,240-token pool, so both policies thrash.
- **One counter-example.** Growing history at 2,048 tokens and C=4: prefix-aware P99 TTFT is 3,086 ms against 1,662 ms. The hash ring placed more sessions on one engine, and the 4-request limit never triggered. Hit rate improved, but load balance got worse.
- **Caveats.** Each cell ran once with 4–64 requests, so P99 is sensitive to individual requests. Prefix-aware cells ran before round-robin cells on the same engine pods. Repeat with alternating order before treating the TTFT deltas as settled.

## PCIe profiling and cudaMemcpyAsync

**Capture.** Run with `make nsys-profile` using Nsight Systems 2026.3.2, a native SGLang 1.0.0 install (torch 2.14.1+cu132) and the same 2 GiB host-reserve patch. The engine used `--hicache-size 10`, `--hicache-io-backend kernel` and `--mem-fraction-static 0.85`, with a 48,496-token device pool. The workload was growing history, C=8, eight distinct 8,192-token contexts and four turns: 32 requests, 0 errors, P99 TTFT 15.3 s, P99 TPOT 64.6 ms and 0.593 req/s. The matching matrix cell measured 15.4 s, 67.7 ms and 0.525 req/s. Outputs:
- `results/nsys/sglang-hicache_c8_p8192.nsys-rep` (20 MB)
- `*_mem_stats.csv`, `*_mem_raw.csv`, `*_api_stats.csv` and `*_overlap.json`

**Whole-trace totals** (`*_mem_stats.csv`, `nsys stats cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum`):

| Direction | Copies | MiB | Total ms | Mean µs | Effective GB/s |
|---|---:|---:|---:|---:|---:|
| D2H | 66,916 | 4,796.1 | 189.1 | 2.83 | 26.59 |
| H2D | 4,623 | 6,051.3 | 804.3 | 173.99 | 7.89 |

**Split by phase.** The SQLite trace was cut at the start of the workload window using the session's UTC start time and the workload's wall-clock window:

| Phase | Direction | Copies | Bytes | Total ms | Mean µs | Effective GB/s | Largest copy |
|---|---|---:|---:|---:|---:|---:|---:|
| Startup (weights, before first request) | H2D | 2,111 | 6.34 GB | 800.2 | 379.1 | 7.93 | 1.24 GB |
| Startup | D2H | 529 | 244 MB | 7.7 | 14.6 | 31.52 | 3.1 MB |
| Workload | D2H | 66,387 | 4.78 GB | 181.4 | 2.73 | 26.38 | 72 KiB |
| Workload | H2D | 2,512 | 2.4 MB | 4.1 | 1.65 | 0.59 | 197 KiB |

- **Host-to-device memcpy is weight loading.** 99.96% of host-to-device memcpy bytes happen before the first request, so the whole-trace H2D row describes model loading, not KV reload.
- **The device-to-host stream is consistent with HiCache write-through.** The workload's D2H stream is many small copies capped at 72 KiB, which is exactly one token's K or V across all 36 layers in FP16. That fits HiCache write-through backup at 26.4 GB/s effective. Confirm the attribution in the timeline before quoting it as pure HiCache traffic.
- **Reloads don't appear as memcpy.** Host-to-device KV reloads run as the `hicache_transfer_per_layer` kernel: 180 launches, 150.8 ms in the workload window. They move data without `cudaMemcpyAsync`, so no byte count is available for them from this trace. Re-capture with `--hicache-io-backend direct` to see reloads as memcpy.
- **API side.** `cudaMemcpyAsync` was called 79,757 times with a median API time of 4.7 µs. Copy activity overlapped kernel execution for only 0.31 ms in total.

**Earlier attempt.** The first capture, started at 19:11, recorded 32/32 connection failures. The engine disconnected on the first batch of 8k prefills, and the `nsys` front-end exited without writing a report, leaving an orphaned agent process behind. The kernel log shows no OOM, and the surviving logs don't show a cause. The rerun with the same settings at 19:18 completed cleanly.

## Refresh and decision criteria

- **Regenerate:** `make plots PLOT_ARGS="--input results/live-igris-91daa25/matrix_summary.json"`. To re-derive the active-window metrics while Prometheus still retains the run, run `results/live-igris-91daa25/scrapes.py` followed by `enrich.py --save`.
- **Before a second sweep:** force a pod restart per cell, so pools start empty, or record pool occupancy at cell start. Alternate A/B order across repeated seeds.
- **Decision:** on this GPU, serve short shared contexts from one vLLM engine. Use HiCache when the device KV pool is the binding constraint, that is long sessions just past the device boundary, and only with enough host RAM. Two time-sliced replicas only make sense with prefix-aware routing. Even then they lose to one engine on TPOT, because each copy of the weights halves the KV pool and forces eager execution.
