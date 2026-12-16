export PATH := $(HOME)/.local/bin:$(PATH)
SETUP := scripts/setup_k8s_gpu.sh
CHART := charts/kv-tier-bench
UV := uv --project workloads
KUBE := kubectl --context k3d-kv-tier-bench
DEPLOY := helm upgrade --install kv-bench $(CHART) --kube-context k3d-kv-tier-bench -n kv-bench --create-namespace --wait
HICACHE_GIB ?= 10
ROUTER_IMAGE ?= kv-tier-router:$(shell git rev-parse --short HEAD)
ROUTER_UV := uv --project router
TWO := $(CHART)/values-2replica-sglang.yaml
.PHONY: test-router router-image deploy-sglang-2x-rr deploy-sglang-2x-prefix single-engine
.PHONY: help setup-check check-env cluster-up cluster-down cluster-status deploy-vllm deploy-sglang deploy-timeslicing port-forward smoke test lint helm-lint clean

help:
	@echo "setup-check check-env cluster-up cluster-down cluster-status deploy-vllm deploy-sglang deploy-sglang-2x-rr deploy-sglang-2x-prefix port-forward smoke test test-router lint helm-lint matrix-dry-run matrix-run plots nsys-dry-run nsys-profile clean"

setup-check check-env:
	$(SETUP) check

cluster-up:
	$(SETUP) up
	$(KUBE) apply -f observability/alerts/slo-rules.yaml
	$(KUBE) -n monitoring create configmap kv-tier-dashboard --from-file=observability/grafana-dashboards/kv-tier-slo-dashboard.json --dry-run=client -o yaml | $(KUBE) apply -f -
	$(KUBE) -n monitoring label configmap kv-tier-dashboard grafana_dashboard=1 --overwrite

cluster-down:
	$(SETUP) down

cluster-status:
	$(SETUP) status

# Release the router NodePort before Helm recreates the single-pod entrypoint.
single-engine:
	@set -e; router=$$($(KUBE) -n kv-bench get svc kv-tier-bench-router --ignore-not-found -o name); \
	if [ -n "$$router" ]; then \
	  $(KUBE) -n kv-bench scale statefulset/kv-tier-bench-engine --replicas=0; \
	  $(KUBE) -n kv-bench wait --for=delete pod -l app.kubernetes.io/component=engine --timeout=180s; \
	  $(SETUP) --disable-time-slicing; \
	  $(KUBE) -n kv-bench patch svc kv-tier-bench-router --type=merge -p '{"spec":{"type":"ClusterIP"}}'; \
	fi

deploy-vllm: single-engine
	$(DEPLOY) --timeout 15m --reset-values --set engine.type=vllm

deploy-sglang: single-engine
	$(DEPLOY) --timeout 15m --reset-values -f $(CHART)/values-sglang-hicache.yaml --set engine.sglang.hicacheSizeGiB=$(HICACHE_GIB)

router-image:
	docker build -t $(ROUTER_IMAGE) router
	k3d image import $(ROUTER_IMAGE) -c kv-tier-bench

deploy-timeslicing: deploy-sglang-2x-prefix
deploy-sglang-2x-rr: STRATEGY := round_robin
deploy-sglang-2x-prefix: STRATEGY := prefix_aware
deploy-sglang-2x-rr deploy-sglang-2x-prefix: router-image
	@set -e; engine=$$($(KUBE) -n kv-bench get deployment kv-tier-bench-engine --ignore-not-found -o name); \
	if [ -n "$$engine" ]; then \
	  $(KUBE) -n kv-bench scale "$$engine" --replicas=0; \
	  $(KUBE) -n kv-bench wait --for=delete pod -l app.kubernetes.io/component=engine --timeout=180s; \
	fi
	$(SETUP) --enable-time-slicing
	$(DEPLOY) --reset-values --timeout 25m -f $(TWO) --set routing.strategy=$(STRATEGY) --set-string router.image=$(ROUTER_IMAGE)

# k3d already exposes 8000 and 9090. Only forward ports that are unavailable.
port-forward:
	@set -e; pids=""; trap 'for pid in $$pids; do kill "$$pid" 2>/dev/null || true; done' EXIT; \
	if ! curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then \
	  svc=$$($(KUBE) -n kv-bench get svc kv-tier-bench-router --ignore-not-found -o name); \
	  $(KUBE) -n kv-bench port-forward $${svc:-svc/kv-tier-bench-engine} 8000:8000 & pids="$$!"; fi; \
	if ! curl -fsS http://127.0.0.1:9090/-/ready >/dev/null 2>&1; then \
	  $(KUBE) -n monitoring port-forward svc/kube-prometheus-stack-prometheus 9090:9090 & pids="$$pids $$!"; fi; \
	wait

smoke:
	$(UV) run python -m workloads.generator --concurrency 4 --prefix-tokens 8192 --turns 4 --warmup 1 --output results/smoke

test-router:
	$(ROUTER_UV) run pytest -v router/tests

test: test-router
	$(UV) run pytest -v workloads/tests

helm-lint:
	helm lint $(CHART)
	helm lint $(CHART) -f $(CHART)/values-sglang-hicache.yaml
	helm lint $(CHART) -f $(TWO)
	helm template kv-bench $(CHART) -n kv-bench -f $(TWO) --set routing.strategy=round_robin >/dev/null

lint: helm-lint
	bash -n $(SETUP)
	bash -n scripts/profile_nsys.sh
	$(ROUTER_UV) lock --check
	$(ROUTER_UV) run python -m compileall -q router/*.py router/tests
	$(UV) run python -m compileall -q scripts/*.py workloads/*.py workloads/tests
	$(UV) run python -c 'import yaml,json,pathlib; [yaml.safe_load(p.read_text()) for p in pathlib.Path("observability").rglob("*.yaml")]; json.load(open("observability/grafana-dashboards/kv-tier-slo-dashboard.json"))'

clean:
	rm -rf scripts/__pycache__ router/__pycache__ router/tests/__pycache__ router/.pytest_cache workloads/__pycache__ workloads/tests/__pycache__ workloads/.pytest_cache

.PHONY: matrix-dry-run matrix-run plots nsys-dry-run nsys-profile
matrix-dry-run:
	$(UV) run python scripts/run_matrix.py --dry-run $(MATRIX_ARGS)

matrix-run:
	$(UV) run python scripts/run_matrix.py $(MATRIX_ARGS)

plots:
	$(UV) run python scripts/plot_results.py --generate-sample-data $(PLOT_ARGS)

nsys-dry-run:
	scripts/profile_nsys.sh --dry-run $(NSYS_ARGS)

nsys-profile:
	scripts/profile_nsys.sh $(NSYS_ARGS)
