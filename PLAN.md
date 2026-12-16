# `kv-tier-k8s-bench` — Architecture & Execution Plan

> **Status**: Architecture Approved for M1 Kickoff  
> **Target Host**: `Igris` (WSL2 Ubuntu 26.04.1 LTS on NVIDIA Blackwell)  
> **Objective**: Build a reproducible, production-grade Kubernetes LLM inference benchmark comparing **vLLM (HBM prefix caching)** vs. **SGLang HiCache (HBM-to-Host DRAM KV offloading)** with **prefix-aware routing**, **Prometheus/Grafana SLO dashboards**, and **Nsight Systems (`nsys`) D2H/H2D profiling**.

---

## 1. Host Audit & Hardware Baseline (`Igris`)

Measured via read-only preflight inspection on `2026-12-16`:

| Dimension | Measured Value | Architectural Implication |
| :--- | :--- | :--- |
| **GPU** | **NVIDIA GeForce RTX 5070 Ti** (`16,303 MiB` total, `1,189 MiB` used by `/Xwayland`, **`~15.1 GiB` free**) | Host actually has **16 GB VRAM** (vs. initial 12 GB assumption), giving headroom for `Qwen/Qwen3-8B-AWQ` + KV cache and making 2-replica GPU time-slicing viable. All chart memory knobs remain parameterized for portability to 12 GB GPUs. |
| **Driver / CUDA** | `NVIDIA-SMI 615.78.05`, WDDM KMD `617.42`, CUDA UMD `13.4` (Blackwell `sm_120`) | vLLM and SGLang container images **must** support Blackwell `sm_120` (PyTorch 2.7+ / CUDA 12.8+ or 13.x) and AWQ Marlin/Triton kernels on `sm_120`. Pin explicit image tags/digests in `values.yaml`. |
| **Host RAM** | `23 GiB` total (`1.4 GiB` used, **`22 GiB` available**), `8.0 GiB` swap | **Critical constraint for M2 `--hicache-size 16`**: 16 GiB pinned host DRAM + k3s + containerd + Prometheus/Grafana + Python/engine host overhead (~4–5 GiB) sits at the edge of the 23 GiB WSL2 limit. See §2.3 for `.wslconfig` guidance, lean observability sizing, and Helm `hicacheSize` overrides. |
| **CPU** | 16 logical cores | Sufficient for k3s control plane, Prometheus, router, and async workload generator without CPU starvation. |
| **Disk** | `789 GiB` available on `/home/hemish` (`1007 GiB` total) | Ample space for HF model cache (`~6 GB`), container images, and `.nsys-rep` traces. Share HF cache via hostPath mount into k3d node. |
| **OS / Kernel** | Ubuntu `26.04.1 LTS` (`resolute`), `Linux 6.18.58.1-microsoft-standard-WSL2` | WSL2 exposes GPUs through `/dev/dxg` and `/usr/lib/wsl/lib`; `nsys` must use `--sample=none --cpuctxsw=none` to avoid WSL2 PMU sampling errors. |

### CLI Toolchain Inventory (`which` check)

| Tool | Status on `Igris` | Provisioning Owner / Action |
| :--- | :--- | :--- |
| `python3` | **Installed** (`/usr/bin/python3`, `3.14.4`) + `uv` (`/home/hemish/.local/bin/uv`) | Track B uses `uv --project workloads` for isolated `.venv` + `pytest`. |
| `docker` | **Missing from PATH** | Prerequisite for M1 Track A (enable Docker Desktop WSL2 integration or install Docker Engine in WSL2). |
| `nvidia-ctk` | **Missing from PATH** | Prerequisite for M1 Track A (`nvidia-container-toolkit` configured for Docker runtime). |
| `k3d` / `kind` | **Missing from PATH** | M1 Track A (`scripts/setup_k8s_gpu.sh` preflight checks & installs `k3d` into `~/.local/bin` via `--install-deps` or prints exact commands). |
| `kubectl` | **Missing from PATH** | M1 Track A (preflight / optional `--install-deps`). |
| `helm` | **Missing from PATH** | M1 Track A (preflight / optional `--install-deps`). |
| `pytest` | **Missing from PATH** | M1 Track B (installed inside `workloads/.venv` via `uv sync`). |
| `nsys` | **Missing from PATH** (`/usr/local/cuda-13.4/bin` has `ncu` only) | M3 (`nsight-systems-cli` via NVIDIA CUDA apt repo or profiling container image bundling `nsys`). |

---

## 2. Core Architectural Design & Capacity Math

### 2.1 Local GPU Kubernetes Runtime: `k3d` (Primary) vs. `kind` + `nvkind` (Fallback)
- **Primary**: **`k3d`** using a custom GPU-enabled k3s node image (`rancher/k3s` + `nvidia-container-toolkit` + `/var/lib/rancher/k3s/agent/etc/containerd/config.toml.tmpl` registering the `nvidia` runtime) launched with `--gpus all`, plus the official `nvdp/nvidia-device-plugin` Helm chart.
  - Why `k3d`: Fast cluster spin-up (~30s), native `--gpus all` passthrough over WSL2 `/dev/dxg`, trivial hostPath bind mount for `${HF_HOME:-$HOME/.cache/huggingface}`, built-in ServiceLB/Traefik disable flag (`--k3s-arg "--disable=traefik@server:0"` to save RAM), and clean NVIDIA Device Plugin time-slicing ConfigMap support for M2.
- **Fallback**: `kind` + `nvkind` if Docker Engine in WSL2 hits containerd runtime template incompatibility. `scripts/setup_k8s_gpu.sh` isolates cluster creation behind a single interface (`check|up|down|status`) so the Helm chart (`charts/kv-tier-bench/`) stays 100% cluster-agnostic.

### 2.2 KV Cache Capacity Math (`Qwen/Qwen3-8B-AWQ`)
Designing workloads that actually force **HBM KV eviction → Host DRAM offload** requires exact KV footprint math:

- **Qwen3-8B KV geometry**: 36 layers, GQA `num_key_value_heads = 8`, `head_dim = 128`, FP16/BF16 KV (`2 bytes × 2` for K+V):
  $$\text{KV bytes/token} = 36 \times 8 \times 128 \times 2 \times 2 = 147{,}456\text{ B/token} = 144\text{ KiB/token} \approx 0.1406\text{ MiB/token}$$
- **Per-prefix KV footprint**:
  - `2k` (`2,048` tokens): `~288 MiB`
  - `8k` (`8,192` tokens): `~1.125 GiB`
  - `16k` (`16,384` tokens): `~2.25 GiB`
- **Available HBM KV cache on RTX 5070 Ti (`16 GiB` VRAM, `gpu-memory-utilization = 0.85` → `~13.6 GiB` budget)**:
  - Model weights (`Qwen3-8B-AWQ` 4-bit): `~5.3–5.8 GiB`
  - Activations, workspace & CUDA graphs: `~1.2–1.5 GiB`
  - **Net HBM KV cache**: **`~6.3–6.8 GiB`** (`~45,000–48,000` cached tokens).
- **Eviction cliff**:
  - Working sets with **≥ 7 unique `8k` prefixes** (`~7.9 GiB`) or **≥ 4 unique `16k` prefixes** (`~9.0 GiB`) overflow HBM KV cache.
  - In this regime, **vLLM** must evict LRU prefix blocks and recompute prefill on subsequent turns (spiking TTFT), while **SGLang HiCache** offloads evicted KV pages asynchronously to Host DRAM and reloads via PCIe `cudaMemcpyAsync` H2D.
- **Context-length safety rule for `16k` sweep**:
  - Because `--max-model-len 16384` caps `prompt_tokens + max_output_tokens`, the `16k` sweep bucket MUST budget `prompt_tokens <= max_model_len - max_output_tokens - safety_margin` (e.g., `15,872` prompt tokens + `256` output tokens + `256` margin = `16,384`, or explicitly configure `15,360` prompt tokens for multi-turn headroom) so requests never fail with HTTP 400 context-overflow errors.

### 2.3 Host RAM Guardrails for WSL2 (`23 GiB` Available)
- Single-replica SGLang HiCache specifies `--hicache-size 16` (`16 GiB` host DRAM).
- To avoid WSL2 swapping (which invalidates H2D/D2H latency measurements) or cgroup OOM kills:
  1. **Recommended host tuning**: If Windows host has ≥ 48–64 GB physical RAM, set `[wsl2] memory=32GB` in `C:\Users\<user>\.wslconfig` and run `wsl --shutdown`.
  2. **Lean observability profile**: `observability/prometheus-values.yaml` disables Alertmanager, `kubeEtcd`, `kubeControllerManager`, `kubeScheduler`, `kubeProxy`, caps Prometheus RAM at `1 GiB` and Grafana at `512 MiB`.
  3. **Parameterized Helm override**: `values-sglang-hicache.yaml` defaults `engine.sglang.hicacheSizeGiB: 16` (matching spec), while documenting `--set engine.sglang.hicacheSizeGiB=10` (for unmodified 23 GiB WSL2 RAM) and `--set engine.sglang.hicacheSizeGiB=6` per pod under 2-replica time-slicing.

### 2.4 Topology & Repository Layout

```text
kv-tier-k8s-bench/
├── PLAN.md                                   # Architect (this document)
├── Makefile                                  # M1 Track B (codex2)
├── scripts/
│   ├── setup_k8s_gpu.sh                      # M1 Track A (codex)
│   ├── run_matrix.py                         # M3
│   └── profile_nsys.sh                       # M3
├── charts/
│   └── kv-tier-bench/                        # M1 Track A (codex) + M2 extensions
│       ├── Chart.yaml
│       ├── values.yaml                       # M1: vLLM Qwen3-8B-AWQ baseline
│       ├── values-sglang-hicache.yaml        # M2: SGLang HiCache values
│       ├── values-timeslicing.yaml           # M2: 2-replica time-slicing + router
│       └── templates/
│           ├── _helpers.tpl
│           ├── engine-deployment.yaml        # Parameterized for vllm | sglang
│           ├── engine-service.yaml           # ClusterIP + Headless Service
│           ├── servicemonitor.yaml           # Prometheus Operator ServiceMonitor
│           ├── router-deployment.yaml        # M2: Prefix-aware reverse proxy
│           ├── router-service.yaml           # M2
│           ├── nvidia-timeslicing-cm.yaml    # M2: Device Plugin time-slicing ConfigMap
│           └── NOTES.txt
├── router/                                   # M2
│   ├── Dockerfile
│   ├── pyproject.toml
│   ├── app.py                                # Async streaming prefix-aware proxy
│   ├── hash_ring.py                          # Consistent hash ring + longest-prefix trie
│   └── tests/
│       └── test_router.py
├── workloads/                                # M1 Track B (codex2)
│   ├── pyproject.toml                        # uv-managed venv (httpx, pytest, pyyaml, etc.)
│   ├── __init__.py
│   ├── prompts.py                            # Deterministic multi-turn shared-prefix synthesizer
│   ├── metrics.py                            # TTFT, TPOT, ITL, E2E, Goodput SLA calculator
│   ├── generator.py                          # Async OpenAI-compatible streaming load driver
│   └── tests/
│       ├── test_metrics.py
│       └── test_generator.py
├── observability/                            # M1 Track B (codex2)
│   ├── prometheus-values.yaml                # Lean kube-prometheus-stack Helm values
│   ├── grafana-dashboards/
│   │   └── kv-tier-slo-dashboard.json        # Provisioned TTFT/TPOT/KV/HiCache/Router dashboard
│   └── alerts/
│       └── slo-rules.yaml                    # PrometheusRule (P99 TTFT > 500ms, P99 TPOT > 50ms)
├── results/                                  # Runtime benchmark outputs (gitignored)
└── BENCHMARK_REPORT.md                       # M3 report template -> populated after sweep
```

---

## 3. Milestone Execution Roadmap

### Milestone 1 (M1): GPU K8s Cluster, vLLM Baseline, Observability & Async Multi-Turn Workload

#### M1 — Track A (`codex`): Local GPU K8s + Umbrella Helm Chart
1. **`scripts/setup_k8s_gpu.sh`**:
   - Subcommands: `check`, `up`, `down`, `status` (plus optional `--install-deps` for user-local `k3d`/`kubectl`/`helm` binaries into `~/.local/bin`).
   - Preflight verifies Docker daemon reachability, `nvidia-ctk` runtime registration, and GPU container passthrough (`nvidia-smi` inside container).
   - Builds/tags a reusable `k3d-k3s-gpu` node image (k3s + `nvidia-container-toolkit` + containerd `nvidia` runtime template), creates cluster `kv-tier-bench` with `--gpus all`, Traefik disabled, and host mount `${HF_HOME:-$HOME/.cache/huggingface}:/var/cache/huggingface`.
   - Deploys `nvdp/nvidia-device-plugin` (`nvidia-device-plugin` namespace `kube-system`), verifies `nvidia.com/gpu: 1` allocatable on node.
   - Creates namespaces `kv-bench` and `monitoring`, installs `kube-prometheus-stack` using `observability/prometheus-values.yaml` (falling back to minimal inline flags if absent), and verifies Prometheus CRDs (`ServiceMonitor`, `PrometheusRule`) exist.
   - Fully idempotent: re-running `up` on an existing healthy cluster succeeds cleanly without wiping cached models.
2. **Umbrella Helm Chart (`charts/kv-tier-bench/`)**:
   - `Chart.yaml`: `apiVersion: v2`, `name: kv-tier-bench`, `version: 0.1.0`.
   - `values.yaml` (vLLM baseline defaults):
     - `engine.type: vllm`
     - `engine.replicaCount: 1`
     - `engine.model: Qwen/Qwen3-8B-AWQ`
     - `engine.vllm.image`: Blackwell-compatible vLLM OpenAI image (pinned tag)
     - `engine.vllm.gpuMemoryUtilization: 0.85`
     - `engine.vllm.maxModelLen: 16384`
     - `engine.vllm.enablePrefixCaching: true`
     - `engine.vllm.extraArgs: []`
     - Exact rendered vLLM args include:
       `--model Qwen/Qwen3-8B-AWQ --gpu-memory-utilization 0.85 --max-model-len 16384 --enable-prefix-caching --port 8000`
     - `cache.hostPath: /var/cache/huggingface` mounted at `/root/.cache/huggingface`, optional `hfTokenSecretName`, `/dev/shm` `emptyDir` (`Memory`, `2Gi`).
     - `runtimeClassName: nvidia`, `resources.limits["nvidia.com/gpu"]: 1`.
     - Probes: `startupProbe` (`/health`, up to 10 min for cold weight download/load), `readinessProbe` (`/health`), `livenessProbe` (`/health`).
     - `templates/engine-service.yaml`: ClusterIP Service `kv-tier-bench-engine` (port `8000`, name `http`) + Headless Service `kv-tier-bench-engine-headless` (`clusterIP: None`, port `8000`) for M2 router pod discovery.
     - `templates/servicemonitor.yaml`: `monitoring.coreos.com/v1` `ServiceMonitor` scraping `/metrics` on port `http` (`interval: 5s`), labeled `release: kube-prometheus-stack`.
     - Stubbed conditional blocks (`engine.type == "sglang"`, `router.enabled: false`, `timeSlicing.enabled: false`) or clean template extensibility so M2 plugs in cleanly.

#### M1 — Track B (`codex2`): Async Multi-Turn Workload Generator, Observability & Makefile
1. **`workloads/`**:
   - `workloads/pyproject.toml`: `uv`-managed Python project (`httpx`, `pyyaml`, `pytest`, `pytest-asyncio`, `aiohttp` or `uvicorn`/`fastapi` for test mocks).
   - `workloads/prompts.py`:
     - Deterministic, seedable synthetic corpus producing realistic structured system prompts + long shared context documents at exact target token budgets (`2k`, `8k`, `16k` with `max_model_len` headroom guard).
     - Multi-turn conversation builder (`turns_per_session`, default `4`; `num_shared_prefixes`, configurable to control HBM working-set pressure > 7 GiB).
   - `workloads/generator.py`:
     - Async `httpx` streaming OpenAI `/v1/chat/completions` client (`stream: true`, `stream_options: {"include_usage": true}`).
     - Records high-resolution `time.perf_counter_ns()` per request: `ttft_ms`, `tpot_ms`, `itl_ms_list`, `e2e_ms`, `prompt_tokens`, `completion_tokens`, `turn_idx`, `prefix_id`, `status_code`, `routed_backend` (from optional `X-Routed-Backend` header), `prefix_affinity` (from optional `X-Prefix-Affinity` header).
     - Concurrency semaphore (`--concurrency`), warmup requests (`--warmup`), JSONL raw trace + JSON summary output (`--output`), plus `--dry-run` / mock server mode.
   - `workloads/metrics.py`:
     - Computes P50/P95/P99 for TTFT, TPOT, ITL, E2E; error rate; request throughput (`req/s`); output token throughput (`tok/s`).
     - **Goodput Calculator**:
       - Default SLA thresholds: `TTFT <= 500.0 ms`, `TPOT <= 50.0 ms`.
       - Computes per-request goodput (`good_requests / wall_time_s`, `good_output_tokens / wall_time_s`), `sla_pass_ratio`, and aggregate `p99_sla_compliant = (p99_ttft_ms <= 500.0 and p99_tpot_ms <= 50.0 and error_rate == 0.0)`.
   - `workloads/tests/test_metrics.py` & `workloads/tests/test_generator.py`:
     - Offline deterministic pytest suite (zero GPU/cluster required) testing SLA boundary conditions, single-token TPOT edge case, SSE streaming chunk parsing, multi-turn history accumulation, concurrency control, and JSON schema stability.
2. **`observability/`**:
   - `observability/prometheus-values.yaml`: Lean `kube-prometheus-stack` Helm values for WSL2 (`serviceMonitorSelectorNilUsesHelmValues: false`, `ruleSelectorNilUsesHelmValues: false`, `alertmanager.enabled: false`, `prometheus.prometheusSpec.scrapeInterval: 5s`, resource caps, Grafana sidecar dashboard provisioning).
   - `observability/grafana-dashboards/kv-tier-slo-dashboard.json`: Valid Grafana dashboard JSON covering:
     - TTFT P50/P95/P99 (500ms SLO threshold) — queries both `vllm:time_to_first_token_seconds_bucket` and `sglang:time_to_first_token_seconds_bucket`
     - TPOT / ITL P50/P95/P99 (50ms SLO threshold) — queries `vllm:time_per_output_token_seconds_bucket` and `sglang:inter_token_latency_seconds_bucket`
     - KV Cache HBM Usage & Prefix Cache Hit Rate (`vllm:*`, `sglang:*`)
     - Request Queue Depth & Running Batch Size
     - Prefix Router Affinity Hit Rate & Per-Backend Distribution (M2 ready)
   - `observability/alerts/slo-rules.yaml`: Valid `monitoring.coreos.com/v1` `PrometheusRule` alerting on P99 TTFT > 0.5s or P99 TPOT > 0.05s.
3. **`Makefile`**:
   - Targets: `help`, `check-env`, `cluster-up`, `cluster-down`, `cluster-status`, `helm-lint`, `deploy-vllm`, `deploy-sglang`, `deploy-timeslicing`, `port-forward`, `smoke`, `test`, `clean`.
   - Delegates cluster lifecycle to `scripts/setup_k8s_gpu.sh` and deployment to `helm upgrade --install` on `charts/kv-tier-bench/` via the shared M1 Interface Contract (§4.2).

---

### Milestone 2 (M2): SGLang HiCache Tiering + Prefix-Aware Router + 2-Replica GPU Time-Slicing

1. **SGLang HiCache Profile (`charts/kv-tier-bench/values-sglang-hicache.yaml`)**:
   - Configures `engine.type: sglang` in `charts/kv-tier-bench/templates/engine-deployment.yaml`.
   - Exact required SGLang flags:
     - `--model-path Qwen/Qwen3-8B-AWQ`
     - `--enable-hierarchical-cache`
     - `--hicache-size 16` *(Helm-parameterized via `engine.sglang.hicacheSizeGiB` with WSL2 RAM caveat documented)*
     - `--hicache-write-policy write_through_selective`
     - `--mem-fraction-static 0.85`
     - `--context-length 16384`
     - `--enable-metrics`
     - `--host 0.0.0.0 --port 8000`
   - Container memory request/limit scaled dynamically from `hicacheSizeGiB + 6Gi` (`emptyDir` `/dev/shm` sized appropriately).
   - `ServiceMonitor` scrapes SGLang `/metrics` automatically.
2. **GPU Time-Slicing for 2 Engine Pods on 1 RTX 5070 Ti (`charts/kv-tier-bench/values-timeslicing.yaml` + `templates/nvidia-timeslicing-cm.yaml`)**:
   - NVIDIA Device Plugin ConfigMap advertising `replicas: 2` for `nvidia.com/gpu` (`renameByDefault: false`, `failRequestsGreaterThanOne: true`).
   - Reconfigures/restarts `nvidia-device-plugin` DaemonSet with this ConfigMap so the single GPU node advertises `nvidia.com/gpu: 2`.
   - **2-Replica VRAM Budget (`Igris` 16 GB RTX 5070 Ti, ~15.1 GiB free)**:
     - Per-pod memory utilization set to `0.42` (`~6.7 GiB` per pod × 2 = `~13.4 GiB` <= `15.1 GiB` free), allowing 2 concurrent `Qwen/Qwen3-8B-AWQ` engine pods (`~5.3 GiB` weights + `~1.4 GiB` activations/KV each).
     - Uses `maxSurge: 0` / staggered readiness or `--enforce-eager` option to avoid transient peak-memory OOM during simultaneous CUDA graph capture.
     - *(Note: On a strict 12 GB GPU where 2× 8B-AWQ weights alone consume ~10.6 GiB, document fallback to 4B-AWQ or SGLang HiCache with minimal HBM KV fraction.)*
3. **Lightweight Prefix-Aware Reverse Proxy (`router/`)**:
   - Async streaming proxy (`router/app.py`, `router/hash_ring.py`, `router/Dockerfile`, `router/tests/test_router.py`).
   - **Routing algorithm**:
     - Canonicalizes OpenAI request prefix (`messages` / `prompt`) into deterministic chunk hashes (e.g., 512-char blocks).
     - **Longest-Prefix Affinity**: Queries a bounded LRU prefix trie/map for the longest previously seen prefix block → pins request to the backend pod holding that KV prefix.
     - **Consistent Hash Ring Fallback**: 128 virtual nodes per healthy backend keyed on the first prefix block hash so cold prefixes distribute deterministically without global coordination.
     - **Bounded Load Skew**: Tracks per-backend active in-flight requests; spills to the next ring replica if target in-flight count exceeds `max_skew_factor * min_inflight` (configurable).
     - **A/B Switch**: `ROUTING_POLICY=prefix_aware|round_robin` (and optional per-request header override `X-Routing-Policy`) for controlled ablation on the same 2-replica cluster.
   - **K8s Service Discovery & Metrics**:
     - Resolves `kv-tier-bench-engine-headless.kv-bench.svc.cluster.local` DNS `A` records every 5s with `/health` circuit breaking.
     - Streams SSE chunks with zero buffering, sets `X-Routed-Backend` and `X-Prefix-Affinity` headers, and exposes Prometheus `/metrics` (`router_requests_total`, `router_inflight_requests`, `router_prefix_affinity_hits_total`, `router_proxy_overhead_seconds`) scraped by `ServiceMonitor`.

---

### Milestone 3 (M3): Automated Matrix Runner, Goodput SLA, `nsys` Profiling & Final Report

1. **Automated Benchmark Matrix Runner (`scripts/run_matrix.py`)**:
   - Sweeps:
     - **Concurrencies**: `1, 4, 8, 16`
     - **Prefix lengths**: `2k (2048), 8k (8192), 16k (15360/16384 within max-model-len budget)`
     - **Configurations**:
       1. `vllm-1x` (HBM prefix caching baseline)
       2. `sglang-hicache-1x` (HBM + Host DRAM HiCache offload)
       3. `2x-round-robin` (2 time-sliced replicas + router `round_robin`)
       4. `2x-prefix-aware` (2 time-sliced replicas + router `prefix_aware`)
   - Features:
     - Warmup + prefix-seed rotation per cell (preventing cross-cell cache leakage).
     - Pre/post Prometheus query snapshots (KV hit rate, HBM cache usage, router affinity hit rate).
     - Evaluates Goodput under SLA (`P99 TTFT <= 500 ms`, `P99 TPOT <= 50 ms`) and computes maximum SLA-compliant concurrency and Goodput (`req/s`, `tok/s`) per configuration × prefix length.
     - Saves raw JSONL + cell summaries + consolidated `results/<run_id>/matrix_summary.csv` and `.json`.
     - Supports `--dry-run`, `--configs`, `--concurrencies`, `--prefixes`, and `--resume`.
2. **Nsight Systems (`nsys`) D2H / H2D `cudaMemcpyAsync` Trace Wrapper (`scripts/profile_nsys.sh`)**:
   - Profiles SGLang HiCache under an HBM-overflowing workload (e.g., `C=8`, `P=8k`/`16k`, 8 distinct prefixes across 4 turns) alongside a vLLM comparison trace.
   - WSL2-safe flags:
     `nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --cuda-memory-usage=true --force-overwrite=true`
   - Post-processes `.nsys-rep` via `nsys stats --report cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum,cuda_api_sum --format csv` and summarizes:
     - `CUDA memcpy DtoH` (HBM → Host DRAM KV eviction) count, total MiB, duration, effective PCIe GB/s
     - `CUDA memcpy HtoD` (Host DRAM → HBM KV prefetch) count, total MiB, duration, effective PCIe GB/s
     - `cudaMemcpyAsync` API call count & compute/transfer overlap evidence.
3. **Final Report Template (`BENCHMARK_REPORT.md`)**:
   - Populated in M3 from `matrix_summary.json` + `nsys stats` CSVs with:
     1. Executive Summary & Headline SLA Goodput Comparison
     2. Reproducibility Manifest (Hardware, WSL2, K8s, Helm Values, Image Digests)
     3. KV Cache Capacity Math & HBM Eviction Regime Analysis
     4. Single-Replica Matrix: vLLM vs. SGLang HiCache (`C={1,4,8,16} × P={2k,8k,16k}`)
     5. Multi-Replica Prefix-Aware Routing Ablation (Round-Robin vs. Prefix-Aware on 2 Time-Sliced Replicas)
     6. Nsight Systems (`nsys`) PCIe H2D/D2H `cudaMemcpyAsync` Profile Analysis
     7. Bottlenecks, WSL2 Caveats & Production Deployment Recommendations

---

## 4. M1 Strict File Ownership & Interface Contract

### 4.1 Strict Non-Overlapping File Ownership (M1)

| Track | Agent | Exclusive Owned Paths (Write Allowed) | Strictly Forbidden Paths (Read-Only / Do Not Touch) |
| :--- | :--- | :--- | :--- |
| **Track A** | `codex` | `scripts/setup_k8s_gpu.sh`, `charts/kv-tier-bench/**` | `workloads/**`, `observability/**`, `Makefile`, `PLAN.md` |
| **Track B** | `codex2` | `workloads/**`, `observability/**`, `Makefile` | `scripts/setup_k8s_gpu.sh`, `charts/kv-tier-bench/**`, `PLAN.md` |
| **Architect** | Principal | `PLAN.md` (and M1 integration verification) | Does not write M1 implementation code during planning phase |

> **Rule**: Neither Track A nor Track B may create top-level files outside their owned paths (e.g., Track B puts Python packaging inside `workloads/pyproject.toml`, not root `pyproject.toml`).

### 4.2 Shared M1 Interface Contract (Frozen Before Parallel Execution)

1. **Namespaces**: `kv-bench` (inference stack), `monitoring` (`kube-prometheus-stack`).
2. **Helm Release Names**: `kv-bench` (chart `charts/kv-tier-bench/`), `kube-prometheus-stack`.
3. **Cluster Script CLI**: `scripts/setup_k8s_gpu.sh {check|up|down|status}` (exit `0` on success, non-zero with actionable stderr on missing prerequisites).
4. **Engine HTTP & Metrics Endpoint**:
   - Service name: `kv-tier-bench-engine` in namespace `kv-bench`, port `8000` (port name: `http`).
   - Headless Service name: `kv-tier-bench-engine-headless` in namespace `kv-bench`, port `8000`.
   - Local port-forward target (used by `Makefile` & `workloads/generator.py`): `http://127.0.0.1:8000`.
   - Health endpoint: `GET /health` → `200 OK`.
   - OpenAI endpoint: `POST /v1/chat/completions` (`model: "Qwen/Qwen3-8B-AWQ"`, streaming SSE supported).
   - Prometheus metrics endpoint: `GET /metrics` on port `http` (`8000`).
5. **Prometheus ServiceMonitor Contract**:
   - Track A labels `ServiceMonitor` with `release: kube-prometheus-stack`.
   - Track B sets `serviceMonitorSelectorNilUsesHelmValues: false` in `observability/prometheus-values.yaml`.
6. **Observability Values Path**:
   - `scripts/setup_k8s_gpu.sh up` automatically passes `-f observability/prometheus-values.yaml` when installing `kube-prometheus-stack` if that file exists.

---

## 5. Acceptance Criteria & Verification Commands

### 5.1 M1 Track A (`codex`) Acceptance Criteria
- [ ] `scripts/setup_k8s_gpu.sh` passes `bash -n` and `shellcheck` (if installed), supports `check|up|down|status`, and is idempotent.
- [ ] `charts/kv-tier-bench/` passes `helm lint` and `helm template` with zero errors.
- [ ] Rendered vLLM Deployment manifest contains exact args: `--model Qwen/Qwen3-8B-AWQ`, `--gpu-memory-utilization 0.85`, `--max-model-len 16384`, `--enable-prefix-caching`, requests `nvidia.com/gpu: 1`, mounts `/root/.cache/huggingface`, and defines `/health` probes.
- [ ] Rendered `ServiceMonitor` targets port `http`, path `/metrics`, and namespace `kv-bench`.
- [ ] On a host with Docker + `nvidia-ctk` + `k3d`/`kubectl`/`helm` installed, `scripts/setup_k8s_gpu.sh up` brings up a GPU-allocatable cluster (`nvidia.com/gpu == 1`) and `helm upgrade --install kv-bench charts/kv-tier-bench -n kv-bench` reaches `Ready` state.

```bash
# Static / offline verification (runs even before cluster bring-up)
bash -n scripts/setup_k8s_gpu.sh
helm lint charts/kv-tier-bench
helm template kv-bench charts/kv-tier-bench -n kv-bench > /tmp/m1-vllm-rendered.yaml
grep -E -- '--gpu-memory-utilization|--max-model-len|--enable-prefix-caching|Qwen/Qwen3-8B-AWQ' /tmp/m1-vllm-rendered.yaml
grep -E 'kind: ServiceMonitor|path: /metrics' /tmp/m1-vllm-rendered.yaml

# Live cluster verification (after prerequisites installed)
./scripts/setup_k8s_gpu.sh check
./scripts/setup_k8s_gpu.sh up
kubectl get nodes -o jsonpath='{.items[0].status.allocatable.nvidia\.com/gpu}{"\n"}'   # Expected: 1
helm upgrade --install kv-bench charts/kv-tier-bench -n kv-bench --create-namespace --wait --timeout 10m
kubectl -n kv-bench get pods,svc,servicemonitor
```

### 5.2 M1 Track B (`codex2`) Acceptance Criteria
- [ ] `uv --project workloads sync` installs all dependencies cleanly into `workloads/.venv` without touching global Python.
- [ ] `uv --project workloads run pytest -v` passes 100% of unit & mock-SSE integration tests (TTFT/TPOT/ITL math, Goodput SLA boundary checks at `500ms`/`50ms`, multi-turn prompt construction, streaming parser).
- [ ] `workloads/generator.py --dry-run` validates prompt token budgets across `2k`, `8k`, `16k` without exceeding `max_model_len=16384`.
- [ ] `observability/grafana-dashboards/kv-tier-slo-dashboard.json` is valid JSON containing TTFT, TPOT, KV cache hit rate, and queue panels with 500ms / 50ms SLO thresholds.
- [ ] `observability/prometheus-values.yaml` and `observability/alerts/slo-rules.yaml` parse cleanly as valid YAML.
- [ ] `Makefile` parses cleanly (`make -n help`, `make -n test`, `make -n deploy-vllm`).

```bash
# Offline verification (no GPU/cluster required)
uv --project workloads sync
uv --project workloads run pytest -v workloads/tests
uv --project workloads run python -m workloads.generator --dry-run --concurrency 4 --prefix-tokens 8192 --turns 4 --max-model-len 16384
python3 -c 'import json; d=json.load(open("observability/grafana-dashboards/kv-tier-slo-dashboard.json")); assert len(d.get("panels", [])) >= 4; print("Dashboard panels:", len(d["panels"]))'
uv --project workloads run python -c 'import yaml; yaml.safe_load(open("observability/prometheus-values.yaml")); yaml.safe_load(open("observability/alerts/slo-rules.yaml")); print("Observability YAML OK")'
make -n help
make -n deploy-vllm
```

### 5.3 M1 End-to-End Integration Gate
- [ ] vLLM pod is `Ready` serving `Qwen/Qwen3-8B-AWQ` on `Igris` GPU; `curl -sf http://127.0.0.1:8000/health` returns `200`.
- [ ] Prometheus target list shows `kv-bench/kv-tier-bench` `UP` and scrapes `vllm:time_to_first_token_seconds_bucket` and `vllm:prefix_cache_hit_rate` (or `vllm:gpu_prefix_cache_hits_total`).
- [ ] `make smoke` runs a 4-concurrency multi-turn workload against live vLLM, writes a valid JSON report with non-zero tokens, valid TTFT/TPOT/Goodput metrics, and shows prefix cache hits increasing on turns 2–4.

```bash
# Port-forward engine (8000) & Prometheus (9090), then run smoke check
curl -sf http://127.0.0.1:8000/health
curl -sf http://127.0.0.1:8000/metrics | grep -E 'vllm:time_to_first_token_seconds|vllm:time_per_output_token_seconds' | head -n 10
curl -sf 'http://127.0.0.1:9090/api/v1/targets' | grep -q '"health":"up"'
make smoke
```

### 5.4 M2 Acceptance Criteria (SGLang HiCache + 2-Replica Time-Slicing + Prefix Router)
- [ ] `helm template kv-bench charts/kv-tier-bench -f charts/kv-tier-bench/values-sglang-hicache.yaml` renders `--enable-hierarchical-cache`, `--hicache-size 16`, `--hicache-write-policy write_through_selective`, and `--enable-metrics`.
- [ ] Single-replica SGLang HiCache pod reaches `Ready`, serves `Qwen/Qwen3-8B-AWQ`, and exposes `/metrics` scraped by Prometheus.
- [ ] GPU time-slicing advertises `nvidia.com/gpu == 2`; 2 engine replicas reach `Ready` simultaneously on the single RTX 5070 Ti without VRAM OOM.
- [ ] `router/` unit tests pass (`pytest router/tests`), and live A/B test (`round_robin` vs. `prefix_aware`) across 2 replicas demonstrates statistically higher KV prefix cache hit rate and lower P99 TTFT under `prefix_aware` routing.

```bash
helm lint charts/kv-tier-bench -f charts/kv-tier-bench/values-sglang-hicache.yaml
helm template kv-bench charts/kv-tier-bench -f charts/kv-tier-bench/values-sglang-hicache.yaml | grep -E -- '--enable-hierarchical-cache|--hicache-size|--hicache-write-policy'
uv --project router run pytest -v router/tests
kubectl get nodes -o jsonpath='{.items[0].status.allocatable.nvidia\.com/gpu}{"\n"}'   # Expected: 2 (when time-slicing enabled)
kubectl -n kv-bench get pods -l app.kubernetes.io/component=engine                      # Expected: 2/2 Running Ready
```

### 5.5 M3 Acceptance Criteria (Matrix Sweep, Goodput SLA, `nsys` Profile & Report)
- [ ] `scripts/run_matrix.py --dry-run` validates all `4 × 3 = 12` concurrency×prefix cells (`C ∈ {1,4,8,16}`, `P ∈ {2k,8k,16k}`) per configuration.
- [ ] Full matrix run completes and produces `results/<run_id>/matrix_summary.json` and `matrix_summary.csv` with Goodput (`SLA: P99 TTFT <= 500ms, P99 TPOT <= 50ms`) computed for every cell.
- [ ] `scripts/profile_nsys.sh` captures a valid `.nsys-rep` trace under HBM-overflow load and extracts `CUDA memcpy HtoD` and `CUDA memcpy DtoH` `cudaMemcpyAsync` CSV summaries via `nsys stats`.
- [ ] `BENCHMARK_REPORT.md` is generated and populated with complete empirical tables, routing ablation delta, and `nsys` D2H/H2D telemetry.

```bash
uv --project workloads run python scripts/run_matrix.py --dry-run
uv --project workloads run python scripts/run_matrix.py --configs vllm-1x,sglang-hicache-1x,2x-round-robin,2x-prefix-aware
./scripts/profile_nsys.sh --engine sglang-hicache --concurrency 8 --prefix-tokens 8192 --out results/nsys/sglang_hicache_c8_p8k
nsys stats --report cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum --format csv results/nsys/sglang_hicache_c8_p8k.nsys-rep
```
