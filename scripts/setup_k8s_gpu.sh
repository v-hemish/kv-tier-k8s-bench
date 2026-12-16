#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:/usr/lib/wsl/lib:$PATH"
cluster=kv-tier-bench
root=$(cd "$(dirname "$0")/.." && pwd)
cuda=nvidia/cuda:12.8.1-base-ubuntu22.04
image=k3d-k3s-gpu:v1.33.5-k3s1
query=(--query-gpu=name,compute_cap,memory.total --format=csv,noheader,nounits)

has() { command -v "$1" >/dev/null; }
error() { echo "$*" >&2; }

gpu_visible() {
    "$@" nvidia-smi "${query[@]}" |
        awk -F ', *' '{print > "/dev/stderr"} $1 ~ /RTX 5070 Ti/ && $2 == "12.0" && $3 >= 15000 {ok=1} END {exit !ok}'
}

check_host() {
    local failed=0 runtime="" docker_ok=0
    if ! gpu_visible; then
        error 'Expected RTX 5070 Ti 16 GB (sm_120). Update the Windows NVIDIA driver, then run wsl --update and wsl --shutdown in PowerShell.'
        failed=1
    fi
    if ! has docker; then
        error 'Enable Docker Desktop WSL2 integration or run: sudo apt-get update && sudo apt-get install -y docker.io && sudo systemctl enable --now docker'
        failed=1
    elif ! runtime=$(docker info --format '{{json .Runtimes}}'); then
        error 'Start Docker Desktop or run sudo systemctl start docker. Check docker info and socket permissions.'
        failed=1
    else
        docker_ok=1
    fi
    if ! has nvidia-ctk || [[ $runtime != *'"nvidia"'* ]]; then
        cat >&2 <<'EOF'
For native WSL2 Docker Engine install/register the NVIDIA runtime:
sudo apt-get update && sudo apt-get install -y curl gpg ca-certificates
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit.gpg
echo 'deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit.gpg] https://nvidia.github.io/libnvidia-container/stable/deb/amd64 /' | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
EOF
        failed=1
    elif (( docker_ok )) && ! gpu_visible docker run --rm --runtime=nvidia --gpus all "$cuda"; then
        error 'GPU passthrough failed. Check docker info, the NVIDIA runtime and WSL2 GPU integration.'
        failed=1
    fi
    return "$failed"
}

install_clients() (
    set -e
    local tmp f url
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    cd "$tmp"
    mkdir -p "$HOME/.local/bin"
    if ! has k3d; then
        url=https://github.com/k3d-io/k3d/releases/download/v5.8.3
        curl -fsSLO "$url/k3d-linux-amd64"
        curl -fsSL "$url/checksums.txt" | awk '$2 ~ /(^|\/)k3d-linux-amd64$/ {print $1 "  k3d-linux-amd64"}' | sha256sum -c -
        install -m755 k3d-linux-amd64 "$HOME/.local/bin/k3d"
    fi
    if ! has kubectl; then
        url=https://dl.k8s.io/release/v1.33.5/bin/linux/amd64/kubectl
        curl -fsSLO "$url"
        curl -fsSL "$url.sha256" | awk '{print $1 "  kubectl"}' | sha256sum -c -
        install -m755 kubectl "$HOME/.local/bin/"
    fi
    if ! has helm; then
        f=helm-v3.18.6-linux-amd64.tar.gz
        curl -fsSLO "https://get.helm.sh/$f"
        curl -fsSL "https://get.helm.sh/$f.sha256sum" | sha256sum -c -
        tar xzf "$f" linux-amd64/helm
        install -m755 linux-amd64/helm "$HOME/.local/bin/"
    fi
)

build_node() {
    docker image inspect "$image" >/dev/null 2>&1 && return 0
    # K3s detects nvidia-container-runtime on PATH and adds the handler
    # to its base containerd template along with the nvidia RuntimeClass.
    docker build -t "$image" - <<'EOF'
FROM rancher/k3s:v1.33.5-k3s1 AS k3s
FROM nvidia/cuda:12.8.1-base-ubuntu22.04
RUN apt-get update && apt-get install -y curl gnupg ca-certificates iptables iproute2 procps \
 && curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey -o /tmp/nvidia.asc \
 && gpg --dearmor -o /usr/share/keyrings/nvidia.gpg /tmp/nvidia.asc \
 && echo 'deb [signed-by=/usr/share/keyrings/nvidia.gpg] https://nvidia.github.io/libnvidia-container/stable/deb/amd64 /' > /etc/apt/sources.list.d/toolkit.list \
 && apt-get update && apt-get install -y nvidia-container-toolkit \
 && mkdir -p /var/lib/rancher/k3s/agent/etc/containerd \
 && echo '{{ template "base" . }}' > /var/lib/rancher/k3s/agent/etc/containerd/config.toml.tmpl
COPY --from=k3s /bin/ /bin/
COPY --from=k3s /var/lib/rancher/k3s/data/cni/ /var/lib/rancher/k3s/data/cni/
ENV PATH="$PATH:/bin/aux"
VOLUME ["/var/lib/kubelet","/var/lib/rancher/k3s","/var/lib/cni","/var/log"]
ENTRYPOINT ["/bin/k3s"]
CMD ["agent"]
EOF
}

kube() { kubectl --context "k3d-$cluster" "$@"; }
gpu_ready() {
    local count
    count=$(kube get nodes -o jsonpath='{.items[0].status.allocatable.nvidia\.com/gpu}') || return 1
    [[ $count =~ ^[1-9][0-9]*$ && ( -z ${1:-} || $count == "$1" ) ]]
}

monitoring() {
    local values="$root/observability/prometheus-values.yaml"
    local opts=(--set alertmanager.enabled=false,kubeEtcd.enabled=false,kubeControllerManager.enabled=false,kubeScheduler.enabled=false,kubeProxy.enabled=false
        --set prometheus.prometheusSpec.resources.limits.memory=1Gi,grafana.resources.limits.memory=512Mi
        --set prometheus.prometheusSpec.serviceMonitorSelectorNilUsesHelmValues=false,prometheus.prometheusSpec.ruleSelectorNilUsesHelmValues=false)
    if [[ -f $values ]]; then opts=(-f "$values"); fi
    helm upgrade --install kube-prometheus-stack kube-prometheus-stack \
        --repo https://prometheus-community.github.io/helm-charts \
        --kube-context "k3d-$cluster" -n monitoring --create-namespace \
        "${opts[@]}" --set prometheus.service.type=NodePort,prometheus.service.nodePort=30090 \
        --set grafana.service.type=NodePort,grafana.service.nodePort=30030 --wait --timeout 10m
    kube get crd servicemonitors.monitoring.coreos.com prometheusrules.monitoring.coreos.com
}

configure_gpu() {
    local mode=$1 deadline expected=1
    local opts=(--reset-values)
    kube label nodes --all nvidia.com/gpu.present=true --overwrite
    if [[ $mode == --enable-time-slicing ]]; then
        expected=2
        kube apply -f "$root/scripts/gpu-time-slicing.yaml"
        opts+=(--set config.name=gpu-time-slicing,config.default=two-replicas)
    fi
    helm upgrade --install nvidia-device-plugin nvidia-device-plugin \
        --repo https://nvidia.github.io/k8s-device-plugin --kube-context "k3d-$cluster" \
        -n kube-system --set runtimeClassName=nvidia "${opts[@]}" --wait --timeout 5m
    # Helm rolls out a changed pod template. Force a reload if only the
    # mounted ConfigMap changed and the previous GPU count is still advertised.
    if ! gpu_ready "$expected"; then
        kube -n kube-system rollout restart daemonset/nvidia-device-plugin
    fi
    kube -n kube-system rollout status daemonset/nvidia-device-plugin --timeout=180s
    deadline=$((SECONDS+180))
    until gpu_ready "$expected"; do
        if (( SECONDS >= deadline )); then
            error "Expected $expected allocatable GPU slots. Inspect kube-system logs for ds/nvidia-device-plugin."
            return 1
        fi
        sleep 3
    done
    echo "Verified $expected allocatable nvidia.com/gpu slot(s)"
}

up() {
    check_host
    install_clients
    local cache=${HF_HOME:-$HOME/.cache/huggingface} clusters
    clusters=$(k3d cluster list --no-headers)
    if ! grep -q "^$cluster[[:space:]]" <<<"$clusters"; then
        mkdir -p "$cache"
        build_node
        k3d cluster create "$cluster" --image "$image" --gpus all \
            --k3s-arg '--disable=traefik@server:0' \
            -p '127.0.0.1:8000:30080@loadbalancer' \
            -p '127.0.0.1:9090:30090@loadbalancer' \
            -p '127.0.0.1:3000:30030@loadbalancer' \
            -v "$(realpath "$cache"):/root/.cache/huggingface@server:0" --wait
    elif [[ $(docker inspect -f '{{.State.Running}}' "k3d-$cluster-server-0") != true ]]; then
        k3d cluster start "$cluster"
    fi
    kube wait --for=condition=Ready nodes --all --timeout=180s
    kube create namespace kv-bench --dry-run=client -o yaml | kube apply -f -
    configure_gpu "$1"
    monitoring
}

case "${1:-}" in
    check)
        failed=0
        check_host || failed=1
        for tool in k3d kubectl helm; do
            if ! has "$tool"; then
                error "Missing $tool. After host setup run $0 up to install in ~/.local/bin."
                failed=1
            fi
        done
        exit "$failed" ;;
    up)
        case "${2:-}" in
            ""|--enable-time-slicing|--disable-time-slicing) up "${2:-}" ;;
            *) error "Unknown up option: $2"; exit 2 ;;
        esac ;;
    --enable-time-slicing|--disable-time-slicing) configure_gpu "$1" ;;
    status|down)
        has k3d || { error "Missing k3d. Run $0 check then $0 up."; exit 1; }
        if [[ $1 == down ]]; then
            k3d cluster delete "$cluster"
        else
            k3d cluster list "$cluster"
            kube get nodes -o 'custom-columns=NAME:.metadata.name,READY:.status.conditions[?(@.type=="Ready")].status,GPU:.status.allocatable.nvidia\.com/gpu'
            kube wait --for=condition=Ready nodes --all --timeout=5s
            gpu_ready || { error 'No allocatable GPU'; exit 1; }
        fi ;;
    *) error "Usage: $0 {check|up [--enable-time-slicing]|down|status|--enable-time-slicing|--disable-time-slicing}"; exit 2 ;;
esac
