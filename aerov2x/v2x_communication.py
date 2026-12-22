"""V2X channel model: per-receiver packet loss + latency with jitter.

Plain Python, no simulator dependency (reusable in CARLA). Each receiver keeps
an object table built from received messages (latest measurement per object).
"""
import heapq
import itertools
import random
from typing import Any, Dict, Iterable, List, Optional, Tuple

from aerov2x.config import ChannelConfig


class V2XChannel:
    def __init__(self, cfg: ChannelConfig, rng: Optional[random.Random] = None):
        self.cfg = cfg
        self.rng = rng or random.Random(0)
        self._queue: List[Tuple[float, int, str, Any]] = []
        self._ctr = itertools.count()
        self.sent = 0
        self.lost = 0
        self.on_packet = None   # optional hook(t, receiver, arrival time or None if lost)

    def sample_latency(self) -> float:
        base = self.cfg.latency_ms / 1000.0
        if base <= 0:
            return 0.0
        j = self.cfg.jitter
        return max(0.0, base * (1.0 + self.rng.uniform(-j, j)))

    def broadcast(self, t: float, payload: Any, receivers: Iterable[str]) -> None:
        for r in receivers:
            self.sent += 1
            if self.rng.random() < self.cfg.loss:
                self.lost += 1
                if self.on_packet:
                    self.on_packet(t, r, None)
                continue
            arrival = t + self.sample_latency()
            if self.on_packet:
                self.on_packet(t, r, arrival)
            heapq.heappush(self._queue, (arrival, next(self._ctr), r, payload))

    def deliver(self, t: float) -> List[Tuple[str, Any]]:
        """Pop every message whose arrival time <= t."""
        out = []
        while self._queue and self._queue[0][0] <= t + 1e-9:
            _, _, r, p = heapq.heappop(self._queue)
            out.append((r, p))
        return out


class ObjectTable:
    """Receiver-side store of remote objects (latest measurement wins)."""

    def __init__(self, timeout_s: float = 1.0):
        self.timeout = timeout_s
        self.objs: Dict[str, Any] = {}

    def update(self, objs: Iterable[Any]) -> None:
        for o in objs:
            old = self.objs.get(o.vid)
            if old is None or o.t >= old.t:
                self.objs[o.vid] = o

    def fresh(self, t: float) -> List[Any]:
        stale = [k for k, o in self.objs.items() if t - o.t > self.timeout]
        for k in stale:
            del self.objs[k]
        return list(self.objs.values())
