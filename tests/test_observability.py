"""
Tests for the structured observability module — spans, events, tracer, and pipeline hooks.
"""
import pytest
from src.infra.observability import Tracer, Span, traced_pipeline_hooks
from src.infra.pipeline import AgentPipeline, PipelineStep, StepStatus


class TestSpan:

    def test_span_duration(self):
        import time
        s = Span(name="test", trace_id="t-001")
        time.sleep(0.05)
        s.finish()
        assert s.duration_ms >= 40

    def test_span_error(self):
        s = Span(name="err", trace_id="t-002")
        s.set_error("something broke")
        s.finish()
        assert s.status == "ERROR"
        assert s.error == "something broke"

    def test_span_events(self):
        s = Span(name="ev", trace_id="t-003")
        s.add_event("checkpoint", {"step": 1})
        s.add_event("done")
        assert len(s.events) == 2
        assert s.events[0].name == "checkpoint"

    def test_span_to_dict(self):
        s = Span(name="d", trace_id="t-004")
        s.add_event("x")
        s.finish()
        d = s.to_dict()
        assert d["name"] == "d"
        assert d["trace_id"] == "t-004"
        assert len(d["events"]) == 1


class TestTracer:

    def test_span_context_manager(self):
        tracer = Tracer("test-tracer")
        with tracer.span("op") as s:
            s.add_event("inside")
        assert len(tracer.spans) == 1
        assert tracer.spans[0].status == "OK"

    def test_span_captures_exception(self):
        tracer = Tracer("err-tracer")
        with pytest.raises(ValueError):
            with tracer.span("bad") as s:
                raise ValueError("fail")
        assert tracer.spans[0].status == "ERROR"
        assert "fail" in tracer.spans[0].error

    def test_report_structure(self):
        tracer = Tracer("report-tracer")
        with tracer.span("a"):
            pass
        with tracer.span("b"):
            pass
        report = tracer.report()
        assert report["total_spans"] == 2
        assert report["error_count"] == 0
        assert "trace_id" in report


class TestTracedPipelineHooks:

    @pytest.mark.asyncio
    async def test_hooks_create_spans(self):
        tracer = Tracer("pipe-trace")
        before, after, on_fail = traced_pipeline_hooks(tracer)

        pipeline = AgentPipeline("traced")
        pipeline.add_step(PipelineStep("s1", lambda ctx: "done"))
        pipeline.add_hook("before_step", before)
        pipeline.add_hook("after_step", after)
        pipeline.add_hook("on_failure", on_fail)

        results = await pipeline.run({})
        assert results[0].status == StepStatus.SUCCESS
        assert len(tracer.spans) == 1
        assert tracer.spans[0].name == "s1"

    @pytest.mark.asyncio
    async def test_hooks_capture_failures(self):
        def failing(ctx):
            raise RuntimeError("broke")

        tracer = Tracer("fail-trace")
        before, after, on_fail = traced_pipeline_hooks(tracer)

        pipeline = AgentPipeline("traced-fail")
        pipeline.add_step(PipelineStep("bad", failing))
        pipeline.add_hook("before_step", before)
        pipeline.add_hook("after_step", after)
        pipeline.add_hook("on_failure", on_fail)

        await pipeline.run({})
        assert len(tracer.spans) == 1
        assert tracer.spans[0].status == "ERROR"
