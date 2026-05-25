"""DermAI API — Redis Caching Service."""
from __future__ import annotations
import hashlib, json, logging, time
from typing import Any, Optional
logger = logging.getLogger("dermai.api.cache")

class CacheService:
    """Redis-backed prediction cache with TTL."""
    def __init__(self, redis_url: str = "redis://localhost:6379/0", ttl: int = 3600):
        self.ttl = ttl; self._client = None; self._hits = 0; self._misses = 0
        try:
            import redis
            self._client = redis.from_url(redis_url, decode_responses=True)
            self._client.ping()
            logger.info("Redis cache connected")
        except Exception as e:
            logger.warning(f"Redis unavailable: {e}. Using in-memory fallback.")
            self._mem: dict[str, tuple[float, str]] = {}

    @staticmethod
    def image_hash(image_bytes: bytes) -> str:
        return hashlib.md5(image_bytes).hexdigest()

    def get_cached(self, key: str) -> Optional[dict]:
        try:
            if self._client:
                data = self._client.get(f"pred:{key}")
                if data: self._hits += 1; return json.loads(data)
            else:
                entry = self._mem.get(f"pred:{key}")
                if entry and time.time() - entry[0] < self.ttl:
                    self._hits += 1; return json.loads(entry[1])
        except Exception: pass
        self._misses += 1; return None

    def cache_prediction(self, key: str, result: dict) -> None:
        try:
            data = json.dumps(result, default=str)
            if self._client: self._client.setex(f"pred:{key}", self.ttl, data)
            else: self._mem[f"pred:{key}"] = (time.time(), data)
        except Exception as e: logger.warning(f"Cache write failed: {e}")

    def invalidate(self, key: str) -> None:
        try:
            if self._client: self._client.delete(f"pred:{key}")
            else: self._mem.pop(f"pred:{key}", None)
        except Exception: pass

    def stats(self) -> dict:
        total = self._hits + self._misses
        return {"hits": self._hits, "misses": self._misses,
                "hit_rate": round(self._hits / max(total, 1), 4), "total": total}

    @property
    def connected(self) -> bool:
        if self._client:
            try: return self._client.ping()
            except Exception: return False
        return True  # in-memory always available
