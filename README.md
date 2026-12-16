# KV tier benchmarks on a single Blackwell GPU

How much multi-turn inference traffic can a 16 GB GPU serve while keeping P99 time to first token under 500 ms and P99 time per output token under 50 ms? This project compares device-only prefix caching, host DRAM offload, and two routing policies on the same Qwen3-8B-AWQ workload. The gates include equality and require zero request errors.

**Evidence status** — The [benchmark report](BENCHMARK_REPORT.md) contains a simulated baseline. The offline suite checks workload budgets, streaming, routing, metrics, and report generation. GPU results require a live run.

## Architecture

```text
WSL2 client                         k3d / kv-bench
workloads.generator -- SSE :8000 --> NodePort 30080
                                       |
                     +-----------------+------------------+
                     | single engine                      | two replicas
                     v                                    v
             vLLM or SGLang                    FastAPI prefix router
                     |                          |                 |
                     |                    engine-0           engine-1
                     |                          +--------+--------+
                     v                                   v
              RTX 5070 Ti <------------------ two GPU time slices
               device KV <---- PCIe ----> pinned DRAM (HiCache only)

engine + router /metrics --> ServiceMonitors --> Prometheus :9090 --> Grafana :3000
scripts/run_matrix.py ----> workload traces + snapshots --> JSON / CSV --> plots
scripts/profile_nsys.sh --> isolated engine process tree --> CUDA trace + copy stats
```

The OpenAI endpoint is `http://127.0.0.1:8000/v1/chat/completions`. Helm release `kv-bench` owns the serving stack. The `monitoring` namespace runs `kube-prometheus-stack`. The router streams raw response chunks and reports `X-Routed-Backend` and `X-Prefix-Affinity` with each response.

## Igris resource budget

| Component | Budget and implication |
|---|---|
| GPU | GeForce RTX 5070 Ti, 16,303 MiB, Blackwell sm_120. Check free VRAM after desktop allocations. |
| Runtime | WSL2 Ubuntu 26.04, CUDA driver interface 13.4. Use sm_120-capable PyTorch, CUDA and AWQ kernels. |
| CPU / host memory | 16 logical cores, 23 GiB RAM, 8 GiB swap. Discard runs with swap activity. |
| Single engine | 0.85 GPU memory fraction. SGLang uses 10 GiB host KV and a 16 GiB pod limit in the matrix. |
| Dual engine | 0.42 fraction and 6 GiB host KV per pod. Two 9 GiB pod limits leave about 5 GiB for WSL2, k3s, monitoring and the router. |
| Storage | Reuse `HF_HOME` or `~/.cache/huggingface`. Reserve space for model images, JSONL and Nsight traces. |

Time-slicing advertises two schedulable slots on one GPU. It provides no VRAM isolation. Two sets of weights compete with KV blocks and CUDA workspaces. Ordered startup reduces transient allocation spikes. Confirm both engines' actual KV pool sizes before comparing throughput.

## Offline quickstart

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

`results/matrix_summary.json` contains nested profiles and per-profile maxima. CSV has one row per profile per cell. Run directories retain manifests, checkpoints and per-request records. The top-level summaries and plots follow the latest completed sweep. To preserve a specific set of figures, supply its archived JSON as the input. All generated results are ignored by Git.

```bash
make matrix-dry-run MATRIX_ARGS="--configs vllm-1x,sglang-hicache-1x --concurrency 4 8 --prefix-tokens 8192"
uv --project workloads run python scripts/plot_results.py --generate-sample-data
make plots PLOT_ARGS="--input results/$(cat results/last-sim)/matrix_summary.json"
```

Plot generation creates a full sample only when the input summary is absent. A filtered sweep can leave panels without matching data. See `results/benchmark_tables.md` and `results/plots/` for the tables and four 300 DPI figures.

## Live Kubernetes quickstart

Enable the Windows NVIDIA driver, WSL2 Docker integration and NVIDIA Container Toolkit. Preflight prints installation commands. Cluster setup installs missing local clients in `~/.local/bin` and mounts the model cache. Confirm the model can be downloaded before a cold start.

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

**Live sweeps change the active Helm release and device plugin configuration.** Use a dedicated cluster. After cluster setup the runner handles topology changes itself.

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

Use a dedicated WSL2 environment with NVIDIA Nsight Systems CLI, the synced workloads environment, and an engine-specific Python installation. Free the GPU first by stopping the benchmark workloads. The profiler launches a separate single engine on loopback port 18000. It does not attach to an existing Kubernetes pod. Set `ENGINE_PYTHON` to an interpreter containing the chosen engine. Use unique output prefixes because repeated captures overwrite their trace.

```bash
make nsys-dry-run NSYS_ARGS="--engine sglang-hicache --concurrency 8 --prefix-tokens 8192"
ENGINE_PYTHON=/path/to/sglang/bin/python make nsys-profile \
  NSYS_ARGS="--engine sglang-hicache --out results/nsys/sglang_c8_p8192"
ENGINE_PYTHON=/path/to/vllm/bin/python scripts/profile_nsys.sh \
  --engine vllm --concurrency 8 --prefix-tokens 8192 --out results/nsys/vllm_c8_p8192
```

The wrapper disables CPU sampling and context-switch capture under WSL2, retains the raw CUDA reports and extracts directional copy totals from SQLite. Inspect the timeline for model startup traffic and kernel overlap before attributing copies to cache migration. Run `make cluster-down` when finished with the disposable k3d cluster.
