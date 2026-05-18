"""
Comprehensive tests for VectorMemoryStore — covers bugs, eviction policy,
persistence, concurrency, edge cases, and vectorised search.
"""
import os
import tempfile
import threading
import numpy as np
from src.memory.memory_store import VectorMemoryStore


def make_embedding(dim=128, seed=None):
    rng = np.random.default_rng(seed)
    v = rng.random(dim)
    return (v / np.linalg.norm(v)).tolist()


class TestVectorMemoryStore:

    def test_add_and_size(self):
        store = VectorMemoryStore()
        store.add("hello world", make_embedding(seed=1))
        assert store.size == 1

    def test_search_returns_similar(self):
        store = VectorMemoryStore(similarity_threshold=0.5)
        emb = make_embedding(seed=42)
        store.add("the quick brown fox", emb)
        results = store.search(emb, top_k=3)
        assert len(results) == 1
        assert results[0].content == "the quick brown fox"

    def test_search_no_results_above_threshold(self):
        store = VectorMemoryStore(similarity_threshold=0.99)
        store.add("entry a", make_embedding(seed=1))
        different_emb = make_embedding(seed=999)
        results = store.search(different_emb, top_k=5)
        assert len(results) == 0

    def test_max_size_eviction(self):
        store = VectorMemoryStore(max_size=3)
        for i in range(5):
            store.add(f"memory {i}", make_embedding(seed=i))
        assert store.size == 3

    def test_lru_eviction_keeps_recently_accessed(self):
        """LRU eviction should keep the most-recently-accessed entries."""
        store = VectorMemoryStore(max_size=3, similarity_threshold=0.0)
        ids = []
        for i in range(3):
            mid = store.add(f"memory {i}", make_embedding(seed=i))
            ids.append(mid)

        store.search(make_embedding(seed=0), top_k=1)

        store.add("memory 3", make_embedding(seed=3))
        assert store.size == 3
        assert store.get_by_id(ids[0]) is not None, "recently accessed should survive"

    def test_delete_existing(self):
        store = VectorMemoryStore()
        mid = store.add("to be deleted", make_embedding(seed=7))
        assert store.delete(mid) is True
        assert store.get_by_id(mid) is None

    def test_delete_nonexistent(self):
        store = VectorMemoryStore()
        assert store.delete("does-not-exist") is False

    def test_mutable_default_metadata_fixed(self):
        """The mutable default arg bug should be fixed — entries must get independent dicts."""
        store = VectorMemoryStore()
        store.add("entry a", make_embedding(seed=1), metadata={"tag": "a"})
        store.add("entry b", make_embedding(seed=2))
        a = store.memories[0]
        b = store.memories[1]
        assert b.metadata is not a.metadata
        assert a.metadata == {"tag": "a"}
        assert b.metadata == {}

    def test_access_count_incremented_on_search(self):
        store = VectorMemoryStore(similarity_threshold=0.0)
        emb = make_embedding(seed=3)
        store.add("tracked memory", emb)
        store.search(emb)
        store.search(emb)
        assert store.memories[0].access_count == 2

    def test_save_and_load_round_trip(self):
        store = VectorMemoryStore()
        emb = make_embedding(seed=10)
        mid = store.add("persistent memory", emb, metadata={"source": "test"})

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            path = f.name

        try:
            store.save_to_disk(path)

            loaded = VectorMemoryStore()
            loaded.load_from_disk(path)
            assert loaded.size == 1

            mem = loaded.get_by_id(mid)
            assert mem is not None
            assert mem.content == "persistent memory"
            assert mem.metadata == {"source": "test"}
            np.testing.assert_allclose(mem.embedding, emb, atol=1e-10)
        finally:
            os.unlink(path)

    def test_duplicate_content_ids(self):
        """Two entries with the same content should get the same MD5-based id."""
        store = VectorMemoryStore()
        id1 = store.add("same content", make_embedding(seed=1))
        id2 = store.add("same content", make_embedding(seed=2))
        assert id1 == id2
        assert store.size == 2

    def test_zero_vector_embedding(self):
        store = VectorMemoryStore(similarity_threshold=0.0)
        store.add("zero", [0.0] * 128)
        results = store.search([0.0] * 128, top_k=5)
        assert len(results) == 0

    def test_concurrent_add_and_search(self):
        store = VectorMemoryStore(similarity_threshold=0.0)
        errors = []

        def adder():
            try:
                for i in range(50):
                    store.add(f"thread-entry-{i}", make_embedding(seed=i + 100))
            except Exception as e:
                errors.append(e)

        def searcher():
            try:
                for _ in range(50):
                    store.search(make_embedding(seed=42), top_k=3)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=adder), threading.Thread(target=searcher)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"Concurrent access errors: {errors}"

    def test_vectorised_search_matches_scalar(self):
        """Vectorised search should produce the same results as naive scalar search."""
        store = VectorMemoryStore(similarity_threshold=0.3)
        seeds = list(range(20))
        for s in seeds:
            store.add(f"entry-{s}", make_embedding(seed=s))

        query = make_embedding(seed=5)
        vectorised = store.search(query, top_k=5)

        scalar_results = []
        for mem in store.memories:
            if mem.embedding:
                score = store._cosine_similarity(query, mem.embedding)
                if score >= store.similarity_threshold:
                    scalar_results.append((score, mem))
        scalar_results.sort(key=lambda x: x[0], reverse=True)
        scalar_top = [m for _, m in scalar_results[:5]]

        assert [m.content for m in vectorised] == [m.content for m in scalar_top]
