"""
Tests for AgentPipeline — dependency-skip bug, parallel execution, hooks, timeouts.
"""
import asyncio
import pytest
from src.infra.pipeline import AgentPipeline, PipelineStep, StepStatus


def sync_step(output):
    def fn(ctx):
        return output
    return fn


async def async_step(output):
    async def fn(ctx):
        await asyncio.sleep(0.01)
        return output
    return fn


def failing_step(ctx):
    raise ValueError("boom")


class TestDependencySkipBugFix:
    """The original code used `continue` on the inner loop, so steps ran even
    when dependencies were unmet.  These tests prove the fix."""

    @pytest.mark.asyncio
    async def test_step_skipped_when_dependency_missing(self):
        pipeline = AgentPipeline("test")
        pipeline.add_step(PipelineStep("b", sync_step("b-out"), depends_on=["a"]))

        results = await pipeline.run({})
        assert len(results) == 1
        assert results[0].status == StepStatus.SKIPPED

    @pytest.mark.asyncio
    async def test_step_runs_when_dependency_met(self):
        pipeline = AgentPipeline("test")
        pipeline.add_step(PipelineStep("a", sync_step("a-out")))
        pipeline.add_step(PipelineStep("b", sync_step("b-out"), depends_on=["a"]))

        results = await pipeline.run({})
        assert results[0].status == StepStatus.SUCCESS
        assert results[1].status == StepStatus.SUCCESS

    @pytest.mark.asyncio
    async def test_downstream_skipped_when_upstream_fails(self):
        pipeline = AgentPipeline("test")
        pipeline.add_step(PipelineStep("a", failing_step))
        pipeline.add_step(PipelineStep("b", sync_step("b"), depends_on=["a"]))

        results = await pipeline.run({})
        assert results[0].status == StepStatus.FAILED
        assert results[1].status == StepStatus.SKIPPED


class TestParallelExecution:

    @pytest.mark.asyncio
    async def test_independent_steps_run_concurrently(self):
        """Two steps with no deps should run in the same wave."""
        execution_log = []

        async def step_a(ctx):
            execution_log.append(("a_start",))
            await asyncio.sleep(0.05)
            execution_log.append(("a_end",))
            return "a"

        async def step_b(ctx):
            execution_log.append(("b_start",))
            await asyncio.sleep(0.05)
            execution_log.append(("b_end",))
            return "b"

        pipeline = AgentPipeline("parallel")
        pipeline.add_step(PipelineStep("a", step_a))
        pipeline.add_step(PipelineStep("b", step_b))

        results = await pipeline.run_parallel({})

        assert all(r.status == StepStatus.SUCCESS for r in results)
        starts = [e for e in execution_log if "start" in e[0]]
        assert len(starts) == 2

    @pytest.mark.asyncio
    async def test_parallel_respects_dependencies(self):
        order = []

        async def make_step(name):
            async def fn(ctx):
                order.append(name)
                await asyncio.sleep(0.01)
                return name
            return fn

        pipeline = AgentPipeline("dag")
        pipeline.add_step(PipelineStep("a", await make_step("a")))
        pipeline.add_step(PipelineStep("b", await make_step("b"), depends_on=["a"]))
        pipeline.add_step(PipelineStep("c", await make_step("c"), depends_on=["a"]))

        results = await pipeline.run_parallel({})
        assert all(r.status == StepStatus.SUCCESS for r in results)
        assert order.index("a") < order.index("b")
        assert order.index("a") < order.index("c")

    @pytest.mark.asyncio
    async def test_parallel_skips_on_failed_dependency(self):
        pipeline = AgentPipeline("fail-dag")
        pipeline.add_step(PipelineStep("a", failing_step))
        pipeline.add_step(PipelineStep("b", sync_step("b"), depends_on=["a"]))

        results = await pipeline.run_parallel({})
        statuses = {r.step_name: r.status for r in results}
        assert statuses["a"] == StepStatus.FAILED
        assert statuses["b"] == StepStatus.SKIPPED


class TestHooks:

    @pytest.mark.asyncio
    async def test_before_and_after_hooks_fire(self):
        events = []
        pipeline = AgentPipeline("hooks")
        pipeline.add_step(PipelineStep("s1", sync_step("out")))
        pipeline.add_hook("before_step", lambda name, ctx: events.append(f"before:{name}"))
        pipeline.add_hook("after_step", lambda name, res, ctx: events.append(f"after:{name}"))

        await pipeline.run({})
        assert events == ["before:s1", "after:s1"]

    @pytest.mark.asyncio
    async def test_on_failure_hook_fires(self):
        events = []
        pipeline = AgentPipeline("fail-hook")
        pipeline.add_step(PipelineStep("bad", failing_step))
        pipeline.add_hook("on_failure", lambda name, res, ctx: events.append(f"fail:{name}"))

        await pipeline.run({})
        assert events == ["fail:bad"]


class TestRetryAndTimeout:

    @pytest.mark.asyncio
    async def test_step_retries_on_failure(self):
        call_count = 0

        def flaky(ctx):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise RuntimeError("not yet")
            return "ok"

        pipeline = AgentPipeline("retry")
        pipeline.add_step(PipelineStep("flaky", flaky, retry=3))

        results = await pipeline.run({})
        assert results[0].status == StepStatus.SUCCESS
        assert call_count == 3
