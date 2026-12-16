"""OpenAI streaming proxy. Run one event loop per router replica."""
import asyncio
from contextlib import asynccontextmanager
import json
import os
from time import perf_counter

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from prometheus_client import (CONTENT_TYPE_LATEST, CollectorRegistry, Counter,
                               Gauge, Histogram, generate_latest)

from .hash_ring import Pool, blocks

STRATEGIES = ("prefix_aware", "round_robin")


class Relay(StreamingResponse):
    """Release the reservation even on cancellation before the first body chunk."""
    def __init__(self, upstream, headers, finish):
        self.upstream = upstream
        self.finish = finish
        super().__init__(upstream.aiter_raw(), status_code=upstream.status_code, headers=headers)

    async def __call__(self, scope, receive, send):
        status = self.status_code
        try:
            await super().__call__(scope, receive, send)
        except httpx.HTTPError:
            status = 502
            raise
        except BaseException:
            status = 499
            raise
        finally:
            self.finish(status)
            await self.upstream.aclose()


def create_app(transport=None):
    strategy = os.getenv("ROUTING_STRATEGY", os.getenv("ROUTING_POLICY", "prefix_aware"))
    if strategy not in STRATEGIES:
        raise ValueError("Invalid ROUTING_STRATEGY")
    urls = os.getenv("BACKEND_URLS", "http://kv-tier-bench-engine:8000")
    pool = Pool([u.strip().rstrip("/") for u in urls.split(",") if u.strip()],
                int(os.getenv("MAX_INFLIGHT_PER_POD", "4")))
    registry = CollectorRegistry()
    requests = Counter("router_requests_total", "Completed proxy requests",
                       ["strategy", "backend", "status"], registry=registry)
    hits = Counter("router_prefix_affinity_hits_total", "Reused prefix mappings", registry=registry)
    spills = Counter("router_load_spillovers_total", "Bounded-load diversions", registry=registry)
    active = Gauge("router_backend_inflight", "Active upstream requests", ["backend"], registry=registry)
    total = Gauge("router_inflight_requests", "Active proxy requests", registry=registry)
    overhead = Histogram("router_proxy_overhead_seconds", "Local routing time", registry=registry)
    for url in pool.loads:
        active.labels(url).set(0)

    async def probe(url):
        try:
            response = await client.get(url + "/health", timeout=3, headers={"Connection": "close"})
            pool.set_health(url, response.is_success)
        except httpx.HTTPError:
            pool.set_health(url, False)

    async def monitor():
        while True:
            await asyncio.sleep(5)
            await asyncio.gather(*(probe(url) for url in pool.loads))

    @asynccontextmanager
    async def lifespan(app):
        nonlocal client
        async with httpx.AsyncClient(transport=transport, timeout=httpx.Timeout(180, connect=5),
                                     trust_env=False) as client:
            await asyncio.gather(*(probe(url) for url in pool.loads))
            task = asyncio.create_task(monitor())
            try:
                yield
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    client = None
    app = FastAPI(lifespan=lifespan)
    app.state.pool = pool

    @app.get("/health")
    async def health():
        return Response(status_code=200 if pool.healthy else 503)

    @app.get("/metrics")
    async def metrics():
        return Response(generate_latest(registry), headers={"Content-Type": CONTENT_TYPE_LATEST})

    @app.get("/v1/models")
    @app.post("/v1/chat/completions")
    async def proxy(request: Request):
        policy = request.headers.get("x-routing-policy", strategy)
        if policy not in STRATEGIES:
            raise HTTPException(400, "Unsupported routing policy")
        body = await request.body()
        started = perf_counter()
        keys = []
        if request.method == "POST":
            try:
                payload = json.loads(body)
                if not isinstance(payload, dict):
                    raise ValueError
                if policy == "prefix_aware":
                    keys = blocks(payload)
            except (TypeError, ValueError, KeyError):
                raise HTTPException(400, "Invalid chat request") from None
        else:
            policy = "round_robin"
        url, affinity = pool.acquire(policy, keys)
        if not url:
            requests.labels(policy, "none", "503").inc()
            raise HTTPException(503, "No healthy backend")
        active.labels(url).inc()
        total.inc()
        if affinity == "hit":
            hits.inc()
        if affinity == "spillover":
            spills.inc()

        def finish(status):
            pool.loads[url] -= 1
            active.labels(url).dec()
            total.dec()
            requests.labels(policy, url, str(status)).inc()
            if status >= 500:
                pool.set_health(url, False)

        try:
            headers = {k: v for k, v in request.headers.items()
                       if k in ("authorization", "content-type", "accept", "x-request-id")}
            headers["accept-encoding"] = "identity"
            req = client.build_request(request.method, url + request.url.path,
                                       params=request.query_params, headers=headers, content=body)
            overhead.observe(perf_counter() - started)
            response = await client.send(req, stream=True)
        except httpx.HTTPError as exc:
            code = 504 if isinstance(exc, httpx.TimeoutException) else 502
            finish(code)
            raise HTTPException(code, "Backend unavailable") from exc
        except BaseException:
            finish(499)
            raise
        if response.is_success and affinity != "spillover":
            pool.remember(url, keys)
        outgoing = {k: v for k, v in response.headers.items()
                    if k in ("content-type", "content-encoding", "retry-after", "x-request-id",
                             "www-authenticate", "cache-control")}
        outgoing.update({"X-Routed-Backend": url, "X-Prefix-Affinity": affinity,
                         "X-Accel-Buffering": "no"})
        return Relay(response, outgoing, finish)

    return app


app = create_app()
