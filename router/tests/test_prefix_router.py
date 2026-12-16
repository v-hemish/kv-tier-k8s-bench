import asyncio

import httpx
import pytest
from prometheus_client.parser import text_string_to_metric_families

from router.hash_ring import blocks
from router.prefix_router import create_app

A, B = "http://a:8000", "http://b:8000"
CHAT = "/v1/chat/completions"


def payload(first="hello", later="more"):
    return {"messages": [{"role": "system", "content": "system"},
                         {"role": "user", "content": first},
                         {"role": "assistant", "content": "answer"},
                         {"role": "user", "content": later}]}


class Chunks(httpx.AsyncByteStream):
    def __init__(self, gate=None):
        self.gate = gate

    async def __aiter__(self):
        yield b"data: hel"
        if self.gate:
            await self.gate.wait()
        yield b"lo\n\ndata: [DONE]\n\n"


@pytest.fixture
async def proxy(monkeypatch):
    monkeypatch.setenv("BACKEND_URLS", A + "," + B)
    monkeypatch.setenv("MAX_INFLIGHT_PER_POD", "1")
    monkeypatch.setenv("ROUTING_STRATEGY", "prefix_aware")
    state = {"status": 200}

    async def backend(request):
        if request.url.path == "/health":
            return httpx.Response(200)
        if state.get("timeout"):
            raise httpx.ReadTimeout("timeout")
        if request.url.path == "/v1/models":
            return httpx.Response(200, stream=httpx.ByteStream(b'{"data":[]}'))
        if state["status"] != 200:
            return httpx.Response(state["status"], headers={"retry-after": "2"},
                                  stream=httpx.ByteStream(b"limit"))
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              stream=Chunks(state.get("gate")))

    app = create_app(httpx.MockTransport(backend))
    state["app"] = app
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://router") as client:
            yield client, app.state.pool, state


def metric(text, name, **labels):
    return next(s.value for f in text_string_to_metric_families(text)
                for s in f.samples if s.name == name and s.labels == labels)


async def test_prefix_and_metrics(proxy):
    client, pool, _ = proxy
    first = await client.post(CHAT, json=payload())
    later = await client.post(CHAT, json=payload(later="different"))
    target = first.headers["x-routed-backend"]
    assert later.headers["x-routed-backend"] == target
    assert first.headers["x-prefix-affinity"] == "miss"
    assert later.headers["x-prefix-affinity"] == "hit"
    assert first.content == b"data: hello\n\ndata: [DONE]\n\n"
    text = (await client.get("/metrics")).text
    assert metric(text, "router_requests_total", strategy="prefix_aware",
                  backend=target, status="200") == 2
    assert metric(text, "router_prefix_affinity_hits_total") == 1
    assert metric(text, "router_backend_inflight", backend=target) == 0
    assert sum(pool.loads.values()) == 0


def test_content_formats_share_prefix_keys():
    parts = payload()
    parts["messages"][0]["content"] = [{"type": "text", "text": "sys"}, {"type": "text", "text": "tem"}]
    parts["messages"][1]["content"] = [{"type": "text", "text": "hello"}]
    later = payload(later="ignored")
    assert blocks(parts) == blocks(payload()) == blocks(later)
    assert blocks(payload(first="other")) != blocks(payload())
    with pytest.raises(TypeError):
        blocks({"messages": [{"role": "user", "content": ["bare"]}]})


async def test_invalid_content_is_400(proxy):
    client, pool, _ = proxy
    bad = {"messages": [{"role": "user", "content": 3}]}
    assert (await client.post(CHAT, json=bad)).status_code == 400
    assert sum(pool.loads.values()) == 0


async def test_distribution(proxy):
    client, _, _ = proxy
    targets = [(await client.post(CHAT, json=payload(str(i)))).headers["x-routed-backend"]
               for i in range(32)]
    assert set(targets) == {A, B}


async def test_round_robin(proxy):
    client, _, _ = proxy
    responses = [await client.post(CHAT, json=payload(), headers={"X-Routing-Policy": "round_robin"})
                 for _ in range(6)]
    assert [r.headers["x-routed-backend"] for r in responses] == [A, B] * 3


async def test_spillover(proxy):
    client, pool, state = proxy
    gate = state["gate"] = asyncio.Event()
    task = asyncio.create_task(client.post(CHAT, json=payload()))
    try:
        async with asyncio.timeout(2):
            while not pool.cache:
                await asyncio.sleep(0)
        del state["gate"]
        other = await client.post(CHAT, json=payload())
        assert other.headers["x-prefix-affinity"] == "spillover"
        assert metric((await client.get("/metrics")).text, "router_load_spillovers_total") == 1
    finally:
        gate.set()
        first = await task
    assert first.headers["x-routed-backend"] != other.headers["x-routed-backend"]
    assert sum(pool.loads.values()) == 0


async def test_error_and_health(proxy):
    client, pool, state = proxy
    assert (await client.get("/v1/models")).json() == {"data": []}
    state["status"] = 429
    error = await client.post(CHAT, json=payload())
    assert error.status_code == 429 and error.text == "limit"
    assert error.headers["retry-after"] == "2"
    state["timeout"] = True
    assert (await client.post(CHAT, json=payload())).status_code == 504
    assert len(pool.healthy) == 1
    assert (await client.get("/health")).status_code == 200
    assert (await client.post(CHAT, json=payload())).status_code == 504
    assert (await client.get("/health")).status_code == 503
    assert (await client.post(CHAT, json=payload())).status_code == 503
    assert sum(pool.loads.values()) == 0


async def test_first_fragment_before_line_end_and_cancellation(proxy):
    # ASGITransport normally collects all response chunks. Drive ASGI directly
    # to check that the first partial SSE line arrives before the stream ends.
    client, pool, state = proxy
    state["gate"] = asyncio.Event()
    received = asyncio.Queue()

    async def send(message):
        if message["type"] == "http.response.body":
            received.put_nowait(message["body"])

    async def receive():
        return {"type": "http.request", "body": b'{"messages":[]}', "more_body": False}

    scope = {"type": "http", "method": "POST", "path": CHAT, "headers": [],
             "query_string": b"", "asgi": {"version": "3.0", "spec_version": "2.4"}}
    task = asyncio.create_task(state["app"](scope, receive, send))
    try:
        assert await asyncio.wait_for(received.get(), 2) == b"data: hel"
        assert sum(pool.loads.values()) == 1
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert sum(pool.loads.values()) == 0
