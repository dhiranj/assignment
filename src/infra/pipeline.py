"""
Agent orchestration pipeline with DAG-based parallel execution,
per-step timeouts, and structured observability hooks.
"""
import asyncio
import time
from typing import Any, Dict, List, Optional, Callable, Set
from enum import Enum
from dataclasses import dataclass, field
from collections import defaultdict


class StepStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class StepResult:
    step_name: str
    status: StepStatus
    output: Any = None
    error: Optional[str] = None
    duration_ms: float = 0.0
    metadata: Dict = field(default_factory=dict)


@dataclass
class PipelineContext:
    """Shared mutable state threaded through all pipeline steps."""
    inputs: Dict[str, Any] = field(default_factory=dict)
    outputs: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


class PipelineStep:
    def __init__(
        self,
        name: str,
        fn: Callable,
        depends_on: Optional[List[str]] = None,
        retry: int = 0,
        timeout: Optional[float] = None,
    ):
        self.name = name
        self.fn = fn
        self.depends_on: List[str] = depends_on or []
        self.retry = retry
        self.timeout = timeout

    async def execute(self, context: PipelineContext) -> StepResult:
        start = time.time()
        for attempt in range(self.retry + 1):
            try:
                if asyncio.iscoroutinefunction(self.fn):
                    coro = self.fn(context)
                    if self.timeout:
                        output = await asyncio.wait_for(coro, timeout=self.timeout)
                    else:
                        output = await coro
                else:
                    output = self.fn(context)

                duration = (time.time() - start) * 1000
                return StepResult(
                    self.name, StepStatus.SUCCESS,
                    output=output, duration_ms=duration,
                )
            except asyncio.TimeoutError:
                duration = (time.time() - start) * 1000
                return StepResult(
                    self.name, StepStatus.FAILED,
                    error=f"Step timed out after {self.timeout}s",
                    duration_ms=duration,
                )
            except Exception as e:
                if attempt == self.retry:
                    duration = (time.time() - start) * 1000
                    return StepResult(
                        self.name, StepStatus.FAILED,
                        error=str(e), duration_ms=duration,
                    )
                await asyncio.sleep(2 ** attempt)
        duration = (time.time() - start) * 1000
        return StepResult(self.name, StepStatus.FAILED, error="Exhausted retries", duration_ms=duration)


class AgentPipeline:
    def __init__(self, name: str):
        self.name = name
        self.steps: List[PipelineStep] = []
        self.hooks: Dict[str, List[Callable]] = {
            "before_step": [],
            "after_step": [],
            "on_failure": [],
        }

    def add_step(self, step: PipelineStep) -> "AgentPipeline":
        self.steps.append(step)
        return self

    def add_hook(self, event: str, fn: Callable) -> None:
        if event in self.hooks:
            self.hooks[event].append(fn)

    async def run(self, inputs: Dict[str, Any]) -> List[StepResult]:
        context = PipelineContext(inputs=inputs)
        results: List[StepResult] = []
        completed: Set[str] = set()

        for step in self.steps:
            deps_met = all(dep in completed for dep in step.depends_on)
            if not deps_met:
                results.append(StepResult(step.name, StepStatus.SKIPPED,
                                          error="Unmet dependencies"))
                continue

            for hook in self.hooks["before_step"]:
                hook(step.name, context)

            result = await step.execute(context)

            if result.status == StepStatus.SUCCESS:
                context.outputs[step.name] = result.output
                completed.add(step.name)
                for hook in self.hooks["after_step"]:
                    hook(step.name, result, context)
            else:
                for hook in self.hooks["on_failure"]:
                    hook(step.name, result, context)

            results.append(result)

        return results

    async def run_parallel(self, inputs: Dict[str, Any]) -> List[StepResult]:
        context = PipelineContext(inputs=inputs)
        results: List[StepResult] = []
        completed: Set[str] = set()
        failed: Set[str] = set()

        step_map = {s.name: s for s in self.steps}
        waves = self._topological_waves(step_map)

        for wave in waves:
            tasks = []
            skipped_in_wave: List[StepResult] = []

            for step in wave:
                unmet = [d for d in step.depends_on if d not in completed]
                has_failed_dep = any(d in failed for d in step.depends_on)

                if unmet or has_failed_dep:
                    sr = StepResult(step.name, StepStatus.SKIPPED,
                                    error="Unmet or failed dependencies")
                    skipped_in_wave.append(sr)
                    continue

                for hook in self.hooks["before_step"]:
                    hook(step.name, context)
                tasks.append((step, step.execute(context)))

            results.extend(skipped_in_wave)

            if tasks:
                step_results = await asyncio.gather(
                    *[t for _, t in tasks], return_exceptions=True
                )
                for (step, _), result in zip(tasks, step_results):
                    if isinstance(result, Exception):
                        sr = StepResult(step.name, StepStatus.FAILED,
                                        error=str(result))
                        failed.add(step.name)
                        for hook in self.hooks["on_failure"]:
                            hook(step.name, sr, context)
                        results.append(sr)
                    elif result.status == StepStatus.SUCCESS:
                        context.outputs[step.name] = result.output
                        completed.add(step.name)
                        for hook in self.hooks["after_step"]:
                            hook(step.name, result, context)
                        results.append(result)
                    else:
                        failed.add(step.name)
                        for hook in self.hooks["on_failure"]:
                            hook(step.name, result, context)
                        results.append(result)

        return results

    def _topological_waves(
        self, step_map: Dict[str, PipelineStep]
    ) -> List[List[PipelineStep]]:
        in_degree: Dict[str, int] = {s.name: 0 for s in self.steps}
        dependents: Dict[str, List[str]] = defaultdict(list)

        for s in self.steps:
            for dep in s.depends_on:
                if dep in step_map:
                    in_degree[s.name] += 1
                    dependents[dep].append(s.name)

        waves: List[List[PipelineStep]] = []
        ready = [name for name, deg in in_degree.items() if deg == 0]

        while ready:
            wave = [step_map[n] for n in ready]
            waves.append(wave)
            next_ready = []
            for name in ready:
                for child in dependents[name]:
                    in_degree[child] -= 1
                    if in_degree[child] == 0:
                        next_ready.append(child)
            ready = next_ready

        return waves

