"""
Structured observability for agent pipelines — spans, events, and metrics.

Usage:
    tracer = Tracer("my-pipeline")
    with tracer.span("step-A") as s:
        do_work()
        s.add_event("checkpoint", {"rows": 42})
    tracer.report()
"""
import time
import threading
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field
from contextlib import contextmanager


@dataclass
class Event:
    name: str
    timestamp: float = field(default_factory=time.time)
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Span:
    name: str
    trace_id: str
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None
    status: str = "OK"
    error: Optional[str] = None
    events: List[Event] = field(default_factory=list)
    attributes: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        if self.end_time is None:
            return (time.time() - self.start_time) * 1000
        return (self.end_time - self.start_time) * 1000

    def add_event(self, name: str, attributes: Optional[Dict[str, Any]] = None) -> None:
        self.events.append(Event(name=name, attributes=attributes or {}))

    def set_error(self, error: str) -> None:
        self.status = "ERROR"
        self.error = error

    def finish(self) -> None:
        self.end_time = time.time()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "trace_id": self.trace_id,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "error": self.error,
            "events": [
                {"name": e.name, "timestamp": e.timestamp, "attributes": e.attributes}
                for e in self.events
            ],
            "attributes": self.attributes,
        }


class Tracer:

    _counter_lock = threading.Lock()
    _counter = 0

    def __init__(self, name: str):
        self.name = name
        self.trace_id = self._next_trace_id()
        self._spans: List[Span] = []
        self._lock = threading.Lock()

    @classmethod
    def _next_trace_id(cls) -> str:
        with cls._counter_lock:
            cls._counter += 1
            return f"trace-{cls._counter:06d}"

    @contextmanager
    def span(self, name: str, attributes: Optional[Dict[str, Any]] = None):
        s = Span(name=name, trace_id=self.trace_id, attributes=attributes or {})
        try:
            yield s
        except Exception as e:
            s.set_error(str(e))
            raise
        finally:
            s.finish()
            with self._lock:
                self._spans.append(s)

    @property
    def spans(self) -> List[Span]:
        with self._lock:
            return list(self._spans)

    def report(self) -> Dict[str, Any]:
        spans = self.spans
        total_ms = sum(s.duration_ms for s in spans)
        errors = [s for s in spans if s.status == "ERROR"]
        return {
            "tracer": self.name,
            "trace_id": self.trace_id,
            "total_spans": len(spans),
            "total_duration_ms": total_ms,
            "error_count": len(errors),
            "spans": [s.to_dict() for s in spans],
        }


def traced_pipeline_hooks(tracer: Tracer):
    """Returns hook functions that automatically create spans for pipeline steps."""
    active_spans: Dict[str, Span] = {}

    def before_step(step_name: str, context: Any) -> None:
        s = Span(name=step_name, trace_id=tracer.trace_id)
        active_spans[step_name] = s

    def after_step(step_name: str, result: Any, context: Any) -> None:
        s = active_spans.pop(step_name, None)
        if s:
            s.attributes["output_keys"] = list(context.outputs.keys()) if hasattr(context, "outputs") else []
            s.finish()
            with tracer._lock:
                tracer._spans.append(s)

    def on_failure(step_name: str, result: Any, context: Any) -> None:
        s = active_spans.pop(step_name, None)
        if s:
            s.set_error(result.error if hasattr(result, "error") else str(result))
            s.finish()
            with tracer._lock:
                tracer._spans.append(s)

    return before_step, after_step, on_failure
