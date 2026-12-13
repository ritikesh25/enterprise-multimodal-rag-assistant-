from rag.ratelimit import RateLimiter


class Clock:
    def __init__(self):
        self.t = 1_800_000_000.0

    def __call__(self):
        return self.t


def test_per_ip_window_and_reset():
    c = Clock()
    rl = RateLimiter(per_ip_per_hour=2, daily_cap=100, clock=c)
    assert rl.check("a") is None and rl.check("a") is None
    assert "Rate limit" in rl.check("a")
    assert rl.check("b") is None  # other visitors unaffected
    c.t += 3601
    assert rl.check("a") is None


def test_daily_cap():
    c = Clock()
    rl = RateLimiter(per_ip_per_hour=100, daily_cap=3, clock=c)
    for ip in "xyz":
        assert rl.check(ip) is None
    assert "today's question limit" in rl.check("w")
    c.t += 86400
    assert rl.check("w") is None


def test_embedded_qdrant_store(tmp_path):
    from qdrant_client import QdrantClient

    from conftest import FakeEmbedder
    from rag.chunking import Chunk
    from rag.store import VectorStore

    store = VectorStore(QdrantClient(path=str(tmp_path / "q")), "demo", FakeEmbedder())
    store.add([Chunk("Parental leave is 16 weeks.", "hr.pdf", 1)])
    assert store.search_hybrid("parental leave", 1)[0]["source"] == "hr.pdf"
