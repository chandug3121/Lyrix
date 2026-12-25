"""Fair-use limits: how many songs and parodies one visitor may start an hour.

Every song and parody is minutes of GPU time and there is one GPU, so the
two routes that queue work count each visitor's jobs over a sliding hour.
Counts live in memory, which is enough because LyriX runs as one process;
a restart forgets them.

A visitor is an IP address. Behind reverse proxies the address comes from
``X-Forwarded-For``, but only as far as ``Settings.trusted_proxies`` says:
a visitor can put anything at the front of that header.
"""

from __future__ import annotations

import ipaddress
import math
import threading
import time
from collections import deque
from typing import Callable

from fastapi import Request

from ..domain.errors import RateLimitError

HOUR = 3600.0


def _wait_text(seconds: int) -> str:
    minutes = math.ceil(seconds / 60)
    return "in a minute" if minutes <= 1 else f"in about {minutes} minutes"


class RateLimiter:
    """At most ``limit`` hits per ``window`` seconds for each key; 0 turns it off."""

    def __init__(
        self, limit: int, what: str, window: float = HOUR, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.limit = limit
        self.what = what  # for the message: "songs" or "parodies"
        self.window = window
        self.clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._next_sweep = clock() + window
        self._lock = threading.Lock()

    def hit(self, key: str) -> None:
        """Count one job, or raise ``RateLimitError`` if the visitor has none left."""
        if self.limit <= 0:
            return
        with self._lock:
            now = self.clock()
            self._sweep(now)
            hits = self._hits.setdefault(key, deque())
            while hits and hits[0] <= now - self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                wait = max(1, math.ceil(hits[0] + self.window - now))
                raise RateLimitError(
                    f"{self.limit} {self.what} per {self.window:.0f}s used up",
                    f"You've made a lot of {self.what} in the last hour. Please try again {_wait_text(wait)}.",
                    retry_after=wait,
                )
            hits.append(now)

    def undo(self, key: str) -> None:
        """Give back the last hit, for a job that couldn't be queued after all."""
        with self._lock:
            hits = self._hits.get(key)
            if hits:
                hits.pop()

    def _sweep(self, now: float) -> None:
        """Once per window, forget visitors who haven't been back."""
        if now < self._next_sweep:
            return
        self._next_sweep = now + self.window
        self._hits = {k: h for k, h in self._hits.items() if h and h[-1] > now - self.window}


def visitor_key(request: Request, trusted_proxies: int = 0) -> str:
    """Who to count a request against: the visitor's IP address.

    Each trusted proxy appends the address it was called from, so the
    visitor is the ``trusted_proxies``-th entry from the right. An IPv6
    visitor is counted by /64, since one connection owns that whole range.
    """
    address = request.client.host if request.client else "unknown"
    if trusted_proxies > 0:
        chain = [part.strip() for part in ",".join(request.headers.getlist("x-forwarded-for")).split(",")]
        if len(chain) >= trusted_proxies and _parse(chain[-trusted_proxies]) is not None:
            address = chain[-trusted_proxies]
    ip = _parse(address)
    if ip is None:
        return address
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return str(ip.ipv4_mapped)
        return str(ipaddress.ip_network((int(ip), 64), strict=False))
    return str(ip)


def _parse(address: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(address)
    except ValueError:
        return None
