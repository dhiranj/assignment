# WRITEUP

## Bugs found

### 1. Mutable default argument in `VectorMemoryStore.add()` — `memory_store.py:34`

`metadata={}` in the function signature means every call that omits metadata shares the **same dict object**. Mutating one entry's metadata silently mutates all others that used the default. Fixed by changing the signature to `metadata: Optional[Dict] = None` with `if metadata is None: metadata = {}` in the body. This is a textbook Python gotcha, but in a production memory store it would cause data corruption that's extremely hard to trace.

### 2. Shared class variable `_tools` in `ToolRegistry` — `tool_base.py:88`

`_tools: Dict[str, Tool] = {}` was a **class variable**, so every `ToolRegistry()` instance shared the same backing dict. Registering a tool in one registry leaked into all others, and `clear()` nuked everything globally. Fixed by moving `_tools` into `__init__` as an instance variable. In a multi-tenant or multi-agent system this would cause tool namespace collisions.

### 3. `continue` skips inner loop in `AgentPipeline.run()` — `pipeline.py:107–110`

The dependency-check loop used `continue` inside `for dep in step.depends_on`, which skipped the inner iteration — not the outer `for step` loop. Steps with unmet dependencies still executed, and a step with N unmet deps would append N spurious SKIPPED results *and* run anyway. Fixed by replacing the inner loop with `all(dep in completed for dep in step.depends_on)` and using `continue` on the outer loop.

### 4. Global `_agent_registry` mutated without lock — `base_agent.py:40`

A `threading.Lock` existed at module level but was never used when writing to `_agent_registry`. Under concurrent agent construction this is a race condition. Fixed by wrapping all registry reads and writes in `with _lock:`.

### 5. Retry logging is 0-indexed — `base_agent.py:56`

`f"Attempt {attempt} failed"` logged "Attempt 0 failed" for the first retry. Operators reading logs would miscount retries. Fixed to `f"Attempt {attempt + 1}/{self.max_retries} failed"`.

### 6. Cost calculation hardcoded and inaccurate — `base_agent.py:82`

`total_tokens * 0.00001` ignores the prompt/completion split and model-specific pricing. A GPT-4 call costs 3–6x more per token than GPT-3.5-turbo. Replaced with a `CostTracker` class that uses a per-model pricing table and separates prompt vs completion tokens.

### 7. `_call_llm_with_tools` duplicates `_call_llm`, skips cost — `base_agent.py:138–161`

Nearly identical to `_call_llm` but didn't update `total_cost`. Eliminated the duplication entirely: both paths now go through a shared `_track_usage` method, and the LLM call is delegated to a single `LLMClient.complete()` call.

### 8. `ToolCallingAgent.run()` doesn't maintain history — `base_agent.py:107–136`

The parent `run()` called `self.history.extend(messages)`, but `ToolCallingAgent.run()` never updated `self.history` until the final response. Tool call messages and intermediate assistant messages were lost. Fixed so every message (user, assistant, tool) is appended to `self.history` as it's produced.

---

## Refactoring decisions

**LLM client abstraction** — Introduced a `LLMClient` protocol (`src/llm/client.py`) that any provider must satisfy: a single `complete()` method returning a frozen `LLMResponse` dataclass with structured token counts and content. `OpenAIClient` is the concrete implementation. This decouples the agent from any specific API, makes testing trivial (swap in a `FakeLLMClient`), and means adding Anthropic or a local model is a one-class change with zero agent modifications.

**Eliminating duplication and dead code** — `_call_llm` and `_call_llm_with_tools` collapsed into two thin methods that both delegate to `self._client.complete()`. A shared `_track_usage()` handles all token/cost bookkeeping. Removed dead code that was never exercised: `ToolResult` (defined but never instantiated), `visualize()` (stub never called or tested), and the `verbose` parameter (stored but never read).

**LRU eviction** — Replaced FIFO with LRU based on `last_accessed_at` timestamps updated on every search hit. In agentic workloads, frequently-retrieved context (tool schemas, user preferences) should survive eviction while stale scratchpad entries get dropped. FIFO would evict the oldest memory regardless of how useful it still is.

**ToolRegistry instance isolation** — Moved `_tools` to `__init__`. Each registry is now independent, which is essential if you want per-agent or per-tenant tool namespaces.

---

## If this were going to production

1. **Persistence and crash recovery** — The memory store is purely in-memory. A process restart loses all context. I'd back it with an embedded store (SQLite + FAISS/Annoy for vectors) and write-ahead logging so agent sessions survive restarts.

2. **Structured observability at the LLM boundary** — Every LLM call should emit a structured span with model, token counts, latency, and cost. The `Tracer` I built is a start, but production needs OpenTelemetry export to Datadog/Jaeger so you can correlate agent behaviour with downstream system metrics.

3. **Rate limiting and circuit breaking** — The current retry logic is naive exponential backoff with no jitter, no rate-limit awareness, and no circuit breaker. A burst of 429s from OpenAI would cause all agents to hammer the API in lockstep. I'd add jitter, respect `Retry-After` headers, and implement a circuit breaker that trips after N consecutive failures.

---

## Extension work

**Parallel pipeline execution** — `run_parallel()` uses Kahn's algorithm to partition steps into topological waves. Steps in the same wave have all dependencies satisfied and run concurrently via `asyncio.gather`. Failed steps propagate: any downstream step with a failed dependency is marked SKIPPED. This is a significant throughput improvement for wide DAGs where independent branches can execute simultaneously.

**Structured observability** — Built a `Tracer` with `Span` and `Event` primitives in `src/infra/observability.py`. Spans are context-managed, automatically capture duration and errors, and support arbitrary events/attributes. `traced_pipeline_hooks()` returns drop-in hooks for `AgentPipeline` that create one span per step. `tracer.report()` returns a structured dict suitable for JSON export.

**Vectorised memory search** — Replaced the per-entry cosine similarity loop with a single matrix-vector multiplication. Embeddings are stacked into a pre-normalised numpy matrix (`_embedding_matrix`), and a search is just `matrix @ normalised_query`. The matrix is lazily rebuilt only when entries are added or deleted (`_matrix_dirty` flag). For 1000 entries with 128-dim embeddings, this is roughly 10–50x faster than the scalar loop because numpy delegates to optimised BLAS routines.

---

## Time spent

Approximately 3.5 hours total: ~45 min reading and cataloguing bugs, ~1 hour on fixes + tests, ~1 hour on refactoring (LLM abstraction, LRU, dedup), ~45 min on extensions (parallel pipeline, observability, vectorised search).

---

## Anything else

- `_cosine_similarity` is kept as a scalar fallback for single-pair comparisons and used in the test that validates vectorised search produces identical results to the naive approach.
- The `FakeLLMClient` in tests satisfies the `LLMClient` protocol at runtime, verified by `isinstance` check — this proves the abstraction is testable without mocking `requests`.
- I'd want to add input validation on embeddings (dimension consistency) and a TTL-based eviction option for time-sensitive agent memory before shipping this.
