from fnmatch import fnmatchcase

import pytest

from src.core.cache_service import RedisCacheService


pytestmark = [pytest.mark.anyio, pytest.mark.parametrize("anyio_backend", ["asyncio"])]


class FakeRedis:
    def __init__(self):
        self.values = {}

    async def setex(self, key, ttl, value):
        self.values[key] = value

    async def get(self, key):
        return self.values.get(key)

    async def scan_iter(self, match, count):
        for key in list(self.values):
            if fnmatchcase(key, match):
                yield key

    async def delete(self, key):
        del self.values[key]


@pytest.fixture
def cache():
    service = RedisCacheService()
    service._redis = FakeRedis()
    service._connected = True
    return service


URL = "https://example.com/a?x=1"
SOURCES = (None, "DefaultWebScraper", "LinkedInScraper")


async def test_cache_isolates_sources_and_unfiltered_results(cache):
    await cache._redis.setex(f"similarity:{URL}:0.0", 60, '{"limit":1,"results":[{}]}')
    for source in SOURCES:
        assert await cache.get_cached_results(URL, 1, source=source) is None
        await cache.set_cached_results(URL, [{"source": source}], 1, source=source)

    for source in SOURCES:
        assert await cache.get_cached_results(URL, 1, source=source) == [{"source": source}]
        assert await cache.get_cached_results(URL, 1, threshold=0.8, source=source) is None


async def test_invalidate_url_removes_only_its_sources_and_thresholds(cache):
    other_url = URL.replace("?", "X")
    await cache.set_cached_results(other_url, [{"id": 7}], 1)
    for source in SOURCES:
        for threshold in (0.0, 0.8):
            await cache.set_cached_results(URL, [{"id": 1}], 1, threshold, source=source)

    await cache.invalidate_url(URL)

    assert await cache.get_cached_results(other_url, 1) == [{"id": 7}]
    assert len(cache._redis.values) == 1
