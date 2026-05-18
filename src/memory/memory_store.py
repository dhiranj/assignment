"""
Memory subsystem with LRU eviction, vectorised batch search, and thread safety.
"""
import time
import json
import threading
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple
import hashlib


@dataclass
class MemoryEntry:
    content: str
    embedding: Optional[List[float]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    last_accessed_at: float = field(default_factory=time.time)
    access_count: int = 0
    id: str = ""

    def __post_init__(self):
        if not self.id:
            self.id = hashlib.md5(self.content.encode()).hexdigest()


class VectorMemoryStore:
    def __init__(self, max_size: int = 1000, similarity_threshold: float = 0.8):
        self.memories: List[MemoryEntry] = []
        self.max_size = max_size
        self.similarity_threshold = similarity_threshold
        self._lock = threading.Lock()
        self._embedding_matrix: Optional[np.ndarray] = None
        self._matrix_dirty = True

    def add(self, content: str, embedding: List[float], metadata: Optional[Dict[str, Any]] = None) -> str:
        if metadata is None:
            metadata = {}

        entry = MemoryEntry(content=content, embedding=embedding, metadata=metadata)

        with self._lock:
            if len(self.memories) >= self.max_size:
                self._evict_lru()

            self.memories.append(entry)
            self._matrix_dirty = True

        return entry.id

    def _evict_lru(self) -> None:
        if not self.memories:
            return
        lru_idx = min(range(len(self.memories)), key=lambda i: self.memories[i].last_accessed_at)
        self.memories.pop(lru_idx)

    def search(self, query_embedding: List[float], top_k: int = 5) -> List[MemoryEntry]:
        with self._lock:
            if not self.memories:
                return []
            results = self._vectorised_search(query_embedding, top_k)
            now = time.time()
            for mem in results:
                mem.access_count += 1
                mem.last_accessed_at = now
            return results

    def _rebuild_matrix(self) -> None:
        valid = [(i, m) for i, m in enumerate(self.memories) if m.embedding]
        if not valid:
            self._embedding_matrix = None
            return
        self._embedding_matrix = np.array([m.embedding for _, m in valid], dtype=np.float64)
        norms = np.linalg.norm(self._embedding_matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self._embedding_matrix /= norms
        self._matrix_dirty = False

    def _vectorised_search(self, query_embedding: List[float], top_k: int) -> List[MemoryEntry]:
        """Batch cosine similarity using a single matrix-vector multiply."""
        if self._matrix_dirty:
            self._rebuild_matrix()

        if self._embedding_matrix is None or len(self._embedding_matrix) == 0:
            return []

        q = np.array(query_embedding, dtype=np.float64)
        q_norm = np.linalg.norm(q)
        if q_norm == 0:
            return []
        q /= q_norm

        scores = self._embedding_matrix @ q

        valid_indices = [i for i, m in enumerate(self.memories) if m.embedding]

        passing: List[Tuple[float, MemoryEntry]] = []
        for matrix_idx, mem_idx in enumerate(valid_indices):
            if scores[matrix_idx] >= self.similarity_threshold:
                passing.append((float(scores[matrix_idx]), self.memories[mem_idx]))

        passing.sort(key=lambda x: x[0], reverse=True)
        return [mem for _, mem in passing[:top_k]]

    def _cosine_similarity(self, a: List[float], b: List[float]) -> float:
        """Scalar fallback — kept for single-pair comparisons."""
        a_arr = np.array(a, dtype=np.float64)
        b_arr = np.array(b, dtype=np.float64)
        dot = np.dot(a_arr, b_arr)
        norm_a = np.linalg.norm(a_arr)
        norm_b = np.linalg.norm(b_arr)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(dot / (norm_a * norm_b))

    def get_by_id(self, memory_id: str) -> Optional[MemoryEntry]:
        with self._lock:
            for mem in self.memories:
                if mem.id == memory_id:
                    return mem
        return None

    def delete(self, memory_id: str) -> bool:
        with self._lock:
            for i, mem in enumerate(self.memories):
                if mem.id == memory_id:
                    self.memories.pop(i)
                    self._matrix_dirty = True
                    return True
        return False

    def save_to_disk(self, path: str) -> None:
        with self._lock:
            data = []
            for mem in self.memories:
                data.append({
                    "id": mem.id,
                    "content": mem.content,
                    "embedding": mem.embedding,
                    "metadata": mem.metadata,
                    "created_at": mem.created_at,
                    "last_accessed_at": mem.last_accessed_at,
                    "access_count": mem.access_count,
                })
            with open(path, "w") as f:
                json.dump(data, f)

    def load_from_disk(self, path: str) -> None:
        with open(path, "r") as f:
            data = json.load(f)
        with self._lock:
            self.memories = []
            for d in data:
                self.memories.append(MemoryEntry(**d))
            self._matrix_dirty = True

    @property
    def size(self) -> int:
        return len(self.memories)
