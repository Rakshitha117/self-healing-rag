"""Thread-safe TTL + LRU query cache for repeated RAG requests."""

import re
import threading
import time
from collections import OrderedDict
from copy import deepcopy
from typing import Any, Callable, Dict, Optional, Tuple


def normalize_cache_key(query: str, namespace: str = "default") -> str:
    """Normalize whitespace and casing so trivial formatting hits the same entry."""
    collapsed = re.sub(r"\s+", " ", (query or "").strip()).casefold()
    return f"{namespace}:{collapsed}"


class QueryCache:
    """In-memory bounded LRU cache with per-entry TTL expiration."""

    def __init__(
        self,
        max_size: int = 256,
        ttl_seconds: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.max_size = max(1, int(max_size))
        self.ttl_seconds = max(0.0, float(ttl_seconds))
        self._clock = clock
        self._lock = threading.RLock()
        self._entries: "OrderedDict[str, Tuple[float, Dict[str, Any]]]" = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, query: str, namespace: str = "default") -> Optional[Dict[str, Any]]:
        """Return a deep copy of a cached response if present and unexpired."""
        key = normalize_cache_key(query, namespace=namespace)
        now = self._clock()
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                self.misses += 1
                return None

            expires_at, value = item
            if self.ttl_seconds > 0 and now >= expires_at:
                del self._entries[key]
                self.misses += 1
                return None

            self._entries.move_to_end(key)
            self.hits += 1
            return deepcopy(value)

    def set(self, query: str, value: Dict[str, Any], namespace: str = "default") -> None:
        """Store a deep copy of ``value`` under the normalized query key."""
        key = normalize_cache_key(query, namespace=namespace)
        expires_at = self._clock() + self.ttl_seconds
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
            elif len(self._entries) >= self.max_size:
                self._entries.popitem(last=False)
                self.evictions += 1
            self._entries[key] = (expires_at, deepcopy(value))

    def invalidate(self) -> int:
        """Clear all entries (e.g., after document ingestion) and return count removed."""
        with self._lock:
            count = len(self._entries)
            self._entries.clear()
            return count

    def stats(self) -> Dict[str, Any]:
        """Return cache utilization and hit-rate metrics."""
        with self._lock:
            total = self.hits + self.misses
            return {
                "size": len(self._entries),
                "max_size": self.max_size,
                "ttl_seconds": self.ttl_seconds,
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
                "hit_rate": round(self.hits / total, 4) if total > 0 else 0.0,
            }

