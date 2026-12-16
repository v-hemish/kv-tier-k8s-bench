"""Single-event-loop routing state. Selection and reservation never await."""
from bisect import bisect_left
from collections import OrderedDict
from hashlib import blake2b
import json


def digest(data):
    return blake2b(data, digest_size=16).digest()


def text(content):
    """Canonical text for str or list-of-parts content, so both formats share keys."""
    if content is None or isinstance(content, str):
        return content or ""
    if not isinstance(content, list):
        raise TypeError("content must be a string or a list of parts")
    out = []
    for part in content:
        if not isinstance(part, dict):
            raise TypeError("content part must be an object")
        if part.get("type", "text") == "text":
            out.append(part["text"])
        else:  # Non-text parts still change the KV prefix.
            out.append(json.dumps(part, sort_keys=True, separators=(",", ":")))
    return "".join(out)


def blocks(payload):
    prefix = []
    for message in payload.get("messages", []):
        role = message["role"]
        if role in ("system", "developer", "user"):
            prefix.append([role, text(message.get("content"))])
        if role == "user":
            break
    raw = json.dumps([payload.get("model"), prefix or payload.get("prompt")],
                     sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    rolling = blake2b(digest_size=16)
    keys = []
    for start in range(0, len(raw), 512):
        rolling.update(raw[start:start + 512])
        keys.append(rolling.digest())
    return keys


class Pool:
    def __init__(self, urls, limit):
        self.loads = dict.fromkeys(urls, 0)
        if not self.loads or limit < 1:
            raise ValueError("Configure at least one backend and a positive inflight limit")
        self.limit = limit
        self.cursor = 0
        self.cache = OrderedDict()
        self.ring = sorted((digest(f"{url}#{i}".encode()), url)
                           for url in self.loads for i in range(128))
        self.healthy = set()

    def set_health(self, url, healthy):
        if healthy:
            self.healthy.add(url)
        elif url in self.healthy:
            self.healthy.remove(url)
            self.cache = OrderedDict((k, v) for k, v in self.cache.items() if v != url)

    def acquire(self, strategy, keys):
        candidates = [url for url in self.loads if url in self.healthy]
        if not candidates:
            return None, "miss"
        if strategy == "round_robin":
            target = candidates[self.cursor % len(candidates)]
            self.cursor += 1
            affinity = "none"
        else:
            target = next((self.cache[k] for k in reversed(keys) if k in self.cache), None)
            affinity = "hit" if target else "miss"
            if not target:
                idx = bisect_left(self.ring, (keys[0],))
                while True:
                    target = self.ring[idx % len(self.ring)][1]
                    if target in self.healthy:
                        break
                    idx += 1
            if self.loads[target] >= self.limit:
                least = min(candidates, key=self.loads.get)
                if self.loads[least] < self.loads[target]:
                    target, affinity = least, "spillover"
        self.loads[target] += 1
        return target, affinity

    def remember(self, target, keys):
        if target in self.healthy:
            for key in keys:
                self.cache[key] = target
                self.cache.move_to_end(key)
                if len(self.cache) > 8192:
                    self.cache.popitem(last=False)
