<div align="center">

# KV tier benchmarks on a single Blackwell GPU

**Device-only prefix caching vs host-DRAM KV offload vs prefix-aware routing: measured live on Kubernetes, one RTX 5070 Ti, under P99 latency SLOs.**

[![Release](https://img.shields.io/badge/release-v1.0.0-2ea44f)](https://github.com/v-hemish/kv-tier-k8s-bench/releases/tag/v1.0.0)
[![Hardware](https://img.shields.io/badge/hardware-RTX%205070%20Ti%20%C2%B7%2016GB-76B900?logo=nvidia&logoColor=white)](#igris-resource-budget)
[![Stack](https://img.shields.io/badge/stack-Kubernetes%20%C2%B7%20Helm-326CE5?logo=kubernetes&logoColor=white)](#architecture)
[![Engines](https://img.shields.io/badge/engines-vLLM%20%C2%B7%20SGLang%20HiCache-8039AA)](BENCHMARK_REPORT.md#single-engine-vllm-vs-sglang-hicache)
[![Profiling](https://img.shields.io/badge/profiling-Nsight%20Systems%202026.3-76B900?logo=nvidia&logoColor=white)](#wsl2-nsight-workflow)
[![Tests](https://img.shields.io/badge/tests-28%20passing-2ea44f)](#offline-quickstart)

[**Live Results**](#live-results) · [**Architecture**](#architecture) · [**Report**](BENCHMARK_REPORT.md) · [**Quickstart**](#quickstart)

</div>

## At a glance

<table>
  <tr>
    <th align="center">Live coverage</th>
    <th align="center">Prefix-aware routing</th>
    <th align="center">HiCache at 15k × C=4</th>
    <th align="center">Nsight Systems</th>
  </tr>
  <tr>
    <td align="center"><h3>40 cells · 2,320 reqs</h3><b>0 errors</b><br><sub>80 profile runs, one RTX 5070 Ti 16 GB</sub></td>
    <td align="center"><h3>+25–26 pp</h3><b>engine cache hits · 3.9× Goodput</b><br><sub>vs round-robin; Goodput at shared 2k, C=4</sub></td>
    <td align="center"><h3>+60%</h3><b>throughput vs vLLM</b><br><sub>0.364 vs 0.227 req/s; 19.7% vs 0.0% hits</sub></td>
    <td align="center"><h3>4.78 GB D2H</h3><b>at 26.4 GB/s</b><br><sub>66,387 <code>cudaMemcpyAsync</code> copies, 2.73 µs mean</sub></td>
  </tr>
</table>

How much multi-turn inference traffic can a 16 GB GPU serve while keeping P99 time to first token under 500 ms and P99 time per output token under 50 ms? This project compares device-only prefix caching, host DRAM offload, and two routing policies on the same Qwen3-8B-AWQ workload. The gates include equality and require zero request errors.

**Evidence status** — **Live.** The [benchmark report](BENCHMARK_REPORT.md) covers run `live-igris-91daa25`: 40 cells, 80 profile runs and 2,320 streamed requests with zero errors on one RTX 5070 Ti 16 GB, plus a Nsight Systems capture of SGLang HiCache.

> [!NOTE]
> The offline suite (`make test lint matrix-dry-run plots nsys-dry-run`) still uses the simulated model, and its outputs are labeled `[DRY-RUN / SIMULATED BASELINE]`.

## Live results

| Live headline | Result |
|---|---|
| Prefix-aware vs round-robin routing, 2 replicas, C=1 | Engine prefix-cache hits +25.0 to +26.3 pp (about 47% → 74%) |
| Prefix-aware vs round-robin, shared 2k context, C=4 | P99 TTFT 880 → 449 ms; Goodput 0.306 → 1.189 req/s (3.9×); the only two-replica pass beyond C=1 |
| SGLang HiCache vs vLLM, 4 × 15,360-token growing sessions | 19.7% vs 0.0% prefix hits; 0.364 vs 0.227 req/s (+60%) |
| Best SLA-qualifying Goodput | vLLM, shared 2k, C=16: 8.94 req/s, 1,144 output tok/s, P99 TTFT 481 ms, P99 TPOT 13.3 ms |
| P99 TTFT ≤ 500 ms at ≥ 8,192 tokens | Not met by any configuration: cold prefill takes 1.7–3.5 s |
| HiCache D2H `cudaMemcpyAsync` (nsys) | 66,387 copies, 4.78 GB, 26.4 GB/s effective, 2.73 µs mean; H2D reloads run as the `hicache_transfer_per_layer` kernel |

> [!TIP]
> **Why prefix-aware routing wins at low concurrency.** A four-turn session has at most 75% reusable turns. Round-robin alternates turns between the two engines, so about half of those turns land on an engine that has never seen the prefix. Prefix-aware routing sends every turn to the same engine and reaches the ideal 75%. The HiCache vs vLLM rows compare two engines, not HiCache on vs off.

### Live results at a glance

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/figures/prefix_routing_hit_rate.png" alt="Engine prefix-cache hits and router affinity, prefix-aware vs round-robin, shared 8,192-token context, live run" width="100%">
      <br><sub><b>Cache reuse and routing affinity.</b> Prefix-aware routing keeps every turn of a session on one replica: engine prefix-cache hits rise from about 50% to 75% at C=1. Round-robin catches up at C≥8, where the per-pod in-flight limit of 4 sends overflow requests to the other replica and router affinity drops to 37.5%.</sub>
    </td>
    <td width="50%" valign="top">
      <img src="docs/figures/goodput_slo_curve.png" alt="SLA-qualifying Goodput by concurrency, growing history, live run" width="100%">
      <br><sub><b>Goodput under both latency limits.</b> SLA-qualifying Goodput with growing histories. Only C=1 cells pass at 2,048 tokens, and nothing passes at 8,192 or more, where cold prefill alone takes 1.7–3.5 s. With a shared context, vLLM passes up to C=16 (8.94 req/s); that workload isn't shown here.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/figures/ttft_p99_by_concurrency.png" alt="P99 time to first token by concurrency, growing history, 8,192 and 15,360 prefix tokens, live run" width="100%">
      <br><sub><b>P99 time to first token.</b> P99 TTFT grows with queueing behind long prefills. Every configuration stays above the 500 ms line at 8,192 and 15,360 tokens. Two-replica configs stop at 8,192 tokens because of their 10,240-token cap.</sub>
    </td>
    <td width="50%" valign="top">
      <img src="docs/figures/hicache_dram_tier_efficiency.png" alt="Device and host HiCache KV occupancy, growing history, 8,192 prefix tokens, live run" width="100%">
      <br><sub><b>KV cache occupancy by memory tier.</b> Active-window peak KV occupancy. Host-tier values are cumulative, because each configuration kept a single engine pod across all its cells (see the report's Method section).</sub>
    </td>
  </tr>
</table>

> [!WARNING]
> **Post-run gauges describe an idle engine.** All 80 post-run `kv_occupancy` snapshots read 0, and the SGLang `cache_hit_rate` gauge differed from the true counter ratio by 33.7 points on average (up to 97.4). The reported metrics come from the active window instead: `results/live-igris-91daa25/scrapes.py` pulled the raw Prometheus series for the whole run, and `enrich.py` recomputed hit rates from counter deltas and occupancy from in-window peaks. All 80 profiles verified, none missing.

Full tables and caveats are in [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md).

## Architecture

```mermaid
flowchart LR
    gen["workloads.generator<br/>async OpenAI SSE client"]

    subgraph k3d["k3d cluster · namespace kv-bench"]
        router["prefix_router · FastAPI<br/>consistent hash ring, 128 vnodes<br/>bounded load, 4 in-flight per pod<br/>Prometheus /metrics"]
        subgraph sts["StatefulSet kv-tier-bench-engine"]
            e0["engine-0<br/>SGLang HiCache or vLLM"]
            e1["engine-1<br/>SGLang HiCache"]
        end
    end

    subgraph tiers["KV memory tiers"]
        direction TB
        hbm[("HBM · RTX 5070 Ti 16 GB<br/>two time slices")]
        dram[("Host DRAM HiCache<br/>pinned KV pool")]
        hbm <-->|"PCIe D2H / H2D"| dram
    end

    subgraph obs["Observability and profiling"]
        direction TB
        prom["Prometheus :9090"] --> graf["Grafana :3000"]
        nsys["Nsight Systems<br/>scripts/profile_nsys.sh"]
    end

    gen -->|"SSE :8000<br/>NodePort 30080"| router
    gen -.->|"single-engine configs<br/>bypass the router"| e0
    router --> e0
    router --> e1
    e0 --> hbm
    e1 --> hbm
    k3d -.->|"/metrics from router<br/>and engines"| prom
    hbm -.->|"CUDA trace<br/>+ copy stats"| nsys
```

The OpenAI endpoint is `http://127.0.0.1:8000/v1/chat/completions`. Helm release `kv-bench` owns the serving stack. The `monitoring` namespace runs `kube-prometheus-stack`. The router streams raw response chunks and reports `X-Routed-Backend` and `X-Prefix-Affinity` with each response. Single-engine configs run one engine pod behind the same NodePort without the router; two-replica configs put the router in front of `engine-0` and `engine-1`. `scripts/run_matrix.py` turns workload traces and Prometheus snapshots into JSON / CSV and plots. `scripts/profile_nsys.sh` profiles an isolated engine process tree for CUDA traces and copy stats.

## Igris resource budget

| Component | Budget and implication |
|---|---|
| GPU | GeForce RTX 5070 Ti, 16,303 MiB, Blackwell sm_120. Check free VRAM after desktop allocations. |
| Runtime | WSL2 Ubuntu 26.04, CUDA driver interface 13.4. Use sm_120-capable PyTorch, CUDA and AWQ kernels. |
| CPU / host memory | 16 logical cores, 23 GiB RAM, 8 GiB swap. Discard runs with swap activity. |
| Single engine | 0.85 GPU memory fraction. SGLang uses `HICACHE_GIB=10` (67,817 tokens = 10.0 GB pinned host KV) inside a 17 GiB pod limit (10 + `hostOverheadGiB: 7`), with the image's host reserve lowered from 10 to 2 GiB. |
| Dual engine | Each 9 GiB pod has a 2 GB host KV cache and a 2 GiB shared-memory ceiling. The two limits leave about 5 GiB for WSL2, k3s, monitoring and the router. |
| Storage | Reuse `HF_HOME` or `~/.cache/huggingface`. Reserve space for model images, JSONL and Nsight traces. |

> [!IMPORTANT]
> **`--mem-fraction-static` and free VRAM.** Time-slicing advertises two schedulable slots on one GPU. It provides no VRAM isolation. Two sets of weights compete with KV blocks and CUDA workspaces. Ordered startup reduces transient allocation spikes. Confirm both engines' actual KV pool sizes before comparing throughput.
>
> **Two-replica limits on Igris.** SGLang profiles free VRAM at each ordered startup. The dual profile uses `--mem-fraction-static 0.88` with a hard `--max-total-tokens 10240` cap. This bounds each FP8 KV pool to 720 MiB. Triton attention avoids a 512 MiB FlashInfer workspace per pod. Compare `max_total_num_tokens` in both startup logs after deployment. The 10,240-token context supports the 8K smoke workload. For live two-replica sweeps use `--prefix-tokens 2048 8192`. The 15,360-token bucket exceeds this profile's context, so the live grid has 40 cells instead of 48.

The pinned image reserves 10 GiB before allocating HiCache, which exceeds a pod's entire memory limit. The chart changes that constant to 2 GiB in the container's writable layer before SGLang starts. The cgroup availability check still runs. Recheck the source path, reserve definition and memory headroom when upgrading the image.

## Quickstart

### Offline quickstart

Run commands from the repository root with Python 3.12+, uv, GNU Make, Bash and Helm on PATH.

```bash
uv --project workloads sync
uv --project router sync
make test
make lint
make matrix-dry-run
make plots
make nsys-dry-run
```

The matrix has 48 deployment cells and 96 profile results. A cell combines one of four topologies, concurrency 1/4/8/16 and prefix length 2,048/8,192/15,360. Each cell runs both `rag_shared_prefix` and `long_context_thrash` for four turns. The largest bucket reserves generation and history space inside 16,384 tokens. Generator output is capped at 128 tokens in these runs.

<details>
<summary><b>Filtered dry runs, result files and plot regeneration</b></summary>

<br>

`results/matrix_summary.json` contains nested profiles and per-profile maxima. CSV has one row per profile per cell. Run directories retain manifests, checkpoints and per-request records. The top-level summaries and plots follow the latest completed sweep. To preserve a specific set of figures, supply its archived JSON as the input. All generated results are ignored by Git.

```bash
make matrix-dry-run MATRIX_ARGS="--configs vllm-1x,sglang-hicache-1x --concurrency 4 8 --prefix-tokens 8192"
uv --project workloads run python scripts/plot_results.py --generate-sample-data
make plots PLOT_ARGS="--input results/$(cat results/last-sim)/matrix_summary.json"
```

Plot generation creates a full sample only when the input summary is absent. A filtered sweep can leave panels without matching data. See `results/benchmark_tables.md` and `results/plots/` for the tables and four 300 DPI figures.

</details>

<details>
<summary><b>Makefile targets</b></summary>

<br>

| Target | What it does |
|---|---|
| `setup-check` / `check-env` | Host preflight via `scripts/setup_k8s_gpu.sh check` |
| `cluster-up` | Create the GPU-enabled k3d cluster with the NVIDIA device plugin and `kube-prometheus-stack`, then apply the SLO rules and Grafana dashboard |
| `cluster-down` / `cluster-status` | Delete the k3d cluster, or check node readiness and allocatable GPUs |
| `deploy-vllm` | Single vLLM engine (`values.yaml`) |
| `deploy-sglang` | Single SGLang HiCache engine (`values-sglang-hicache.yaml`, `HICACHE_GIB`, default 10) |
| `deploy-sglang-2x-rr` / `deploy-sglang-2x-prefix` | Two time-sliced SGLang replicas behind the router (`values-2replica-sglang.yaml`), round-robin or prefix-aware; builds and imports the router image |
| `port-forward` | Forward 8000 and 9090 only when the k3d ports are unavailable |
| `smoke` | 4-concurrency, 8,192-token, four-turn workload against the live endpoint |
| `test` / `test-router` | Workload and router unit tests |
| `lint` / `helm-lint` | Helm lint and render, script syntax, lockfile and Python compile checks, observability YAML/JSON parse |
| `matrix-dry-run` / `matrix-run` | Simulated or live sweep via `scripts/run_matrix.py` (`MATRIX_ARGS`) |
| `plots` | Figures and tables from `results/matrix_summary.json` (`PLOT_ARGS`) |
| `nsys-dry-run` / `nsys-profile` | Print or run the Nsight Systems capture (`NSYS_ARGS`, `ENGINE_PYTHON`) |
| `clean` | Remove Python caches |

</details>

### Host prerequisites (Ubuntu 26.04 on WSL2)

Run inside WSL2. Docker and the toolkit need systemd as PID 1. If `ps -p 1 -o comm=` does not print `systemd`, add `[boot]` / `systemd=true` to `/etc/wsl.conf` and run `wsl.exe --shutdown` from Windows.

<details>
<summary><b>Install Docker Engine, NVIDIA Container Toolkit and Nsight Systems</b></summary>

<br>

```bash
# Docker Engine (native, not Docker Desktop)
sudo apt-get update && sudo apt-get install -y ca-certificates curl gnupg make
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}") stable" \
  | sudo tee /etc/apt/sources.list.d/docker.list
sudo apt-get update && sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"   # then open a new WSL shell

# NVIDIA Container Toolkit
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker

# Nsight Systems (from NVIDIA CUDA repo matching the 13.4 driver; use ubuntu2404 if needed)
rel=ubuntu$(. /etc/os-release && echo "${VERSION_ID//./}")
curl -fsSLO "https://developer.download.nvidia.com/compute/cuda/repos/$rel/x86_64/cuda-keyring_1.1-1_all.deb"
sudo dpkg -i cuda-keyring_1.1-1_all.deb && rm -f cuda-keyring_1.1-1_all.deb
sudo apt-get update && sudo apt-get install -y cuda-nsight-systems-13-4

nvidia-smi && nsys --version && scripts/setup_k8s_gpu.sh check
```

</details>

`make nsys-profile` also needs `ENGINE_PYTHON` pointing at a native engine install whose version matches the chart image and supports sm_120.

### Live Kubernetes quickstart

Install the Windows NVIDIA driver only (never a Linux driver inside WSL2), native Docker Engine and the NVIDIA Container Toolkit as described in [Host prerequisites](#host-prerequisites-ubuntu-2604-on-wsl2). Preflight reports anything missing. Cluster setup installs missing local clients in `~/.local/bin` and mounts the model cache. Confirm the model can be downloaded before a cold start.

```bash
export PATH="$HOME/.local/bin:$PATH"
scripts/setup_k8s_gpu.sh check
make cluster-up
make cluster-status
make deploy-vllm
curl -fsS http://127.0.0.1:8000/health
make smoke
make deploy-sglang
make deploy-sglang-2x-rr
make deploy-sglang-2x-prefix
```

The two-replica Make targets build and import the router image and enable time-slicing. For manual setup use `scripts/setup_k8s_gpu.sh up --enable-time-slicing` or `scripts/setup_k8s_gpu.sh --enable-time-slicing` on an existing cluster. Use `make port-forward` when local NodePorts are unavailable.

> [!CAUTION]
> **Live sweeps change the active Helm release and device plugin configuration.** Use a dedicated cluster. After cluster setup the runner handles topology changes itself.

```bash
make matrix-run MATRIX_ARGS="--configs vllm-1x --concurrency 1 --prefix-tokens 2048"
make matrix-run
# Resume an interrupted live run with its original filters
make matrix-run MATRIX_ARGS="--resume"
make plots
```

Each cell invokes a Make deployment target with Helm readiness waiting, probes HTTP health and sends five unmeasured requests. Prometheus is queried before and after each timed profile. Check `*-prom.json` for missing samples. The run records effective Helm values and pod image IDs. For reproducible comparisons retain the commit, driver versions, image digests and original run directory. Repeated deployments can be expensive.

## Routing and measurement trade-offs

The router hashes cumulative 512-byte blocks of the system prompt and first user turn. It looks up the longest cached prefix and falls back to a consistent ring with 128 virtual nodes per backend. The bounded LRU keeps 8,192 mappings. At four active requests on the preferred pod, a less-loaded healthy pod can receive the request. Spillover reduces queueing but can cause recomputation. `ROUTING_STRATEGY` selects the default policy and `X-Routing-Policy` overrides it per request.

The client measures visible SSE content and reasoning arrivals. TPOT uses server-reported output tokens. Chunk gaps can include multiple tokens. Fixed synthetic assistant replies keep history lengths comparable. Compare tail latency, passing requests/s and output tokens/s together. Engine prefix hits and router affinity are different metrics.

## WSL2 Nsight workflow

Use a dedicated WSL2 environment with NVIDIA Nsight Systems CLI, the synced workloads environment, and an engine-specific Python installation. Free the GPU first with `helm uninstall kv-bench --kube-context k3d-kv-tier-bench -n kv-bench` (the next `make deploy-*` or `make matrix-run` recreates it). The profiler launches a separate single engine on loopback port 18000. It does not attach to an existing Kubernetes pod. Set `ENGINE_PYTHON` to an interpreter containing the chosen engine. Use unique output prefixes because repeated captures overwrite their trace.

```bash
make nsys-dry-run NSYS_ARGS="--engine sglang-hicache --concurrency 8 --prefix-tokens 8192"
ENGINE_PYTHON=/path/to/sglang/bin/python make nsys-profile \
  NSYS_ARGS="--engine sglang-hicache --out results/nsys/sglang_c8_p8192"
ENGINE_PYTHON=/path/to/vllm/bin/python scripts/profile_nsys.sh \
  --engine vllm --concurrency 8 --prefix-tokens 8192 --out results/nsys/vllm_c8_p8192
```

The wrapper disables CPU sampling and context-switch capture under WSL2, retains the raw CUDA reports and extracts directional copy totals from SQLite. Inspect the timeline for model startup traffic and kernel overlap before attributing copies to cache migration.

> [!WARNING]
> **H2D reloads are a kernel, not `cudaMemcpyAsync`.** On Igris, 99.96% of H2D memcpy bytes were weight loading before the first request. With `--hicache-io-backend kernel` (the chart default), HiCache reloads run as the `hicache_transfer_per_layer` kernel and never appear in the memcpy reports. Split the trace by phase, or re-capture with `--hicache-io-backend direct`, before quoting H2D bandwidth.

The WSL2 pod and native runs both log an `mlock` warning (RLIMIT_MEMLOCK 64 MiB). The buffer stays pinned, and the measured runs were unaffected. Run `make cluster-down` when finished with the disposable k3d cluster.
