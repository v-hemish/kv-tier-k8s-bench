# KV cache tiering and prefix routing on Igris

**[DRY-RUN / SIMULATED BASELINE]** All latency, throughput and hit-rate values below come from an illustrative capacity model. No live GPU measurement or Nsight trace is claimed. The report tests the analysis workflow. The live comparison remains open.

## Executive summary

At 8,192 tokens with independent growing histories the model places the vLLM eviction boundary between four and eight sessions. It gives single-engine HiCache the highest qualifying throughput at eight sessions. The two-replica simulation assumes better locality with prefix-aware routing. This assumption needs a live A/B test.

**[DRY-RUN / SIMULATED BASELINE]** Growing history, 8,192 prefix tokens

| Simulated configuration | Largest passing C | Peak qualifying req/s | Peak qualifying output tok/s | P99 TTFT at C8, ms | P99 TPOT at C8, ms |
|---|---:|---:|---:|---:|---:|
| vLLM 1× | 8 | 1.670 | 213.703 | 479.2 | 35.2 |
| SGLang HiCache 1× | 8 | 1.851 | 236.898 | 457.1 | 32.4 |
| SGLang 2× round-robin | 4 | 0.860 | 110.133 | 511.1 | 42.0 |
| SGLang 2× prefix-aware | 8 | 1.538 | 196.886 | 483.0 | 38.7 |

## Method and reproducibility

| Item | Specification |
|---|---|
| Target | Igris, RTX 5070 Ti 16 GB Blackwell sm_120, 23 GiB WSL2 RAM, 16 logical CPUs |
| Model | Qwen/Qwen3-8B-AWQ, tensor parallelism 1, maximum model length 16,384 |
| Deployment | k3d cluster kv-tier-bench, Helm release kv-bench, Prometheus in monitoring |
| Profiles | Shared retrieval context and independent growing histories, four turns per session |
| Grid | C = 1, 4, 8, 16. P = 2,048, 8,192, 15,360. Four configurations. 48 cells and 96 profile runs. |
| Live warmup | Five requests per cell on a separate seed. Seed rotation across cells and profiles. |
| Live manifest | Pending. Record git SHA, WSL2 kernel, driver, CUDA, k3s, Helm and image digests from each cell's pods.txt and values.txt. |

Each timed profile sends 4 × C requests. A 128-token output budget leaves room for the longest growing history. Fixed synthetic replies control conversation growth. The generator uses monotonic timestamps, first content or reasoning arrival, last token arrival and server usage counts. A single-token response receives TPOT of zero. With only 4–64 observations per profile, P99 is sensitive to individual requests. Repeat independently before drawing conclusions.

### Device memory and the eviction boundary

For 36 layers, eight KV heads, 128 dimensions, two tensors and two bytes per element, one token occupies 147,456 bytes or 144 KiB. An 8,192-token prefix occupies 1.125 GiB. Six distinct prefixes require 6.75 GiB and eight require 9 GiB before history. With the plan's estimated 6.3–6.8 GiB single-engine device KV pool, six is borderline and seven exceeds capacity. A 15,360-token prefix occupies about 2.11 GiB. Shared prefixes can reduce these totals substantially.

The dry-run model assumes 6.5 GiB of device KV for one engine, 1.6 GiB combined for two, 22,000 prefill tokens/s and 20 GiB/s for host reload. It models queueing, reuse loss and host capacity, with 10 GiB single-engine or 12 GiB combined host KV. The 0.57 round-robin locality factor and load-dependent affinity penalty are hypotheses. Absolute latency, eviction and routing improvements are uncalibrated.

### Goodput and SLO analysis

A request qualifies when TTFT ≤ 500 ms and TPOT ≤ 50 ms. The generator divides qualifying requests and their output tokens by timed wall seconds. The matrix additionally sets qualifying Goodput to zero whenever P99 TTFT exceeds 500 ms, P99 TPOT exceeds 50 ms or any request fails. Raw throughput and per-request Goodput remain available. Maximum passing concurrency and peak Goodput are computed independently.

**[DRY-RUN / SIMULATED BASELINE]** Peak qualifying requests/s for growing history across the sampled concurrency levels

| Configuration | 2,048 | 8,192 | 15,360 |
|---|---:|---:|---:|
| vLLM | 2.667 | 1.670 | 0 |
| HiCache | 2.667 | 1.851 | 0 |
| Round-robin | 1.453 | 0.860 | 0 |
| Prefix-aware | 1.582 | 1.538 | 0 |

At 15,360 tokens cold prefill alone takes about 698 ms under the model. Zero qualifying Goodput means every sampled concurrency failed the aggregate gate. Requests still completed. At 8,192 tokens and C8 the simulated vLLM prefix hit fraction falls to 49.0% while HiCache retains 75.0%. The extra host capacity reduces modeled recomputation but introduces transfer cost.

## Two-replica routing A/B

**[DRY-RUN / SIMULATED BASELINE]** Shared retrieval context, 8,192 tokens, C8

| Policy | Engine prefix hits | Router affinity hits | P99 TTFT | P99 TPOT | Qualifying req/s |
|---|---:|---:|---:|---:|---:|
| Round-robin | 55.2% | 0% | 373.4 ms | 40.4 ms | 1.475 |
| Prefix-aware | 88.2% | 68.2% | 319.5 ms | 36.2 ms | 1.686 |

The modeled difference is +33.0 percentage points in engine hits and −53.9 ms in P99 TTFT. Router hits reflect mapping reuse. Engine hits reflect actual cached tokens in live operation. For the live A/B, alternate policy order, repeat with independent seeds and compare spillovers and load by backend. Verify both replicas actually serve requests.

**Free-VRAM caveat** — Two SGLang processes with `--mem-fraction-static 0.42` share the same physical GPU. The setting provides no hard partition or guarantee that a second model fits. SGLang sizes its static pool from the memory it sees free at startup. Because `podManagementPolicy: OrderedReady` starts `engine-1` only after `engine-0` holds about 6.7 GiB, the second engine can receive a much smaller KV pool than the first or fail with `Not enough memory`. The simulation's 1.6 GiB combined device KV reflects this. Compare `max_total_num_tokens` in both pods' startup logs before accepting any two-replica row. Record the resulting token capacity, desktop usage, swap, OOM events and any reduced context limit. A row with a failed or undersized second replica is invalid for the A/B.

## PCIe profiling and cudaMemcpyAsync

**[DRY-RUN / SIMULATED BASELINE]** Placeholder for paired traces at C8, eight distinct 8,192-token contexts, four turns. No transfer figures have been fabricated.

| Engine | Direction | Copies | MiB | Total ms | Mean µs | Effective GB/s |
|---|---|---:|---:|---:|---:|---:|
| vLLM | D2H | — | — | — | — | — |
| vLLM | H2D | — | — | — | — | — |
| HiCache | D2H | — | — | — | — | — |
| HiCache | H2D | — | — | — | — | — |

Use the paired [capture commands](README.md#wsl2-nsight-workflow). Populate the table from `*_mem_stats.csv`, dividing nanoseconds by 1,000,000 for total ms and 1,000 for mean µs. Bytes divided by summed activity nanoseconds give effective decimal GB/s. Use `*_api_stats.csv` and `*_overlap.json` for API call counts and copy/kernel overlap. API calls and device activities can have different counts. The full trace includes startup and unrelated transfers. Correlate D2H writes and H2D reloads with turn boundaries in the timeline before attributing them to HiCache. Kernel-based transfers may be absent from memcpy summaries. An empty report cannot establish zero offload.

## Refresh and decision criteria

Run `make matrix-run` then `make plots`. Archive the live manifest, snapshots, JSONL traces and `results/benchmark_tables.md` with the four figures under `results/plots/`. Replace each simulated table and conclusion with the corresponding live data and identify the run ID. Missing Prometheus samples remain null. SGLang hit rate is a sampled gauge, while vLLM and router ratios use counter deltas when available. Check scrape timing and counter resets before comparing them.

Prefer the simplest configuration that sustains both latency gates under representative load. Require reproducible improvements across runs before adopting a second weight copy or host offload. Validate the real RAM margin and measure PCIe contention first.
