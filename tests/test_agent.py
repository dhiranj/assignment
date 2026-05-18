"""
Tests for BaseAgent and ToolCallingAgent — registry thread safety,
cost tracking, retry logging, history management, and LLM client abstraction.
"""
import threading
import pytest
from unittest.mock import MagicMock
from src.agents.base_agent import BaseAgent, ToolCallingAgent, _agent_registry, _lock, get_agent
from src.llm.client import LLMClient, LLMResponse
from src.tools.tool_base import Tool


class FakeLLMClient:

    def __init__(self, responses=None):
        self._responses = list(responses or [])
        self._call_idx = 0
        self.calls = []

    def complete(self, messages, model, temperature, timeout, tools=None):
        self.calls.append({
            "messages": messages, "model": model,
            "temperature": temperature, "tools": tools,
        })
        if self._call_idx < len(self._responses):
            resp = self._responses[self._call_idx]
            self._call_idx += 1
            return resp
        return LLMResponse(
            content="default response", tool_calls=[],
            prompt_tokens=10, completion_tokens=5, total_tokens=15, model=model,
        )


def _clear_registry():
    with _lock:
        _agent_registry.clear()


class TestRegistryThreadSafety:

    def setup_method(self):
        _clear_registry()

    def test_concurrent_registration(self):
        errors = []

        def register_agents(prefix, count):
            try:
                for i in range(count):
                    BaseAgent(
                        name=f"{prefix}-{i}",
                        llm_client=FakeLLMClient(),
                    )
            except Exception as e:
                errors.append(e)

        threads = [
            threading.Thread(target=register_agents, args=(f"t{t}", 20))
            for t in range(5)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0
        assert len(_agent_registry) == 100

    def test_get_agent_helper(self):
        _clear_registry()
        agent = BaseAgent(name="lookup-test", llm_client=FakeLLMClient())
        assert get_agent("lookup-test") is agent
        assert get_agent("nonexistent") is None


class TestBaseAgent:

    def setup_method(self):
        _clear_registry()

    def test_run_returns_llm_content(self):
        client = FakeLLMClient([
            LLMResponse("hello!", [], 10, 5, 15, "gpt-4"),
        ])
        agent = BaseAgent("test-agent", llm_client=client)
        result = agent.run("hi")
        assert result == "hello!"

    def test_retry_logging_is_one_indexed(self):
        """Attempt numbers should be 1-based, not 0-based."""
        import logging

        logs = []
        handler = logging.Handler()
        handler.emit = lambda record: logs.append(record.getMessage())

        fail_client = FakeLLMClient()
        fail_client.complete = MagicMock(side_effect=RuntimeError("network error"))

        from src.agents import base_agent
        base_agent.logger.addHandler(handler)
        base_agent.logger.setLevel(logging.ERROR)

        try:
            agent = BaseAgent("retry-test", max_retries=2, llm_client=fail_client)
            agent.run("test")

            assert any("Attempt 1/2" in log for log in logs)
            assert not any("Attempt 0" in log for log in logs)
        finally:
            base_agent.logger.removeHandler(handler)

    def test_cost_tracking_uses_per_model_rates(self):
        client = FakeLLMClient([
            LLMResponse("reply", [], prompt_tokens=100, completion_tokens=50,
                         total_tokens=150, model="gpt-4"),
        ])
        agent = BaseAgent("cost-test", llm_client=client)
        agent.run("test")

        assert agent.prompt_tokens == 100
        assert agent.completion_tokens == 50
        assert agent.total_cost > 0
        expected = 100 * (0.03 / 1000) + 50 * (0.06 / 1000)
        assert abs(agent.total_cost - expected) < 1e-10

    def test_history_tracks_user_and_assistant(self):
        client = FakeLLMClient([
            LLMResponse("world", [], 5, 3, 8, "gpt-4"),
        ])
        agent = BaseAgent("hist", llm_client=client)
        agent.run("hello")

        assert len(agent.history) == 2
        assert agent.history[0] == {"role": "user", "content": "hello"}
        assert agent.history[1] == {"role": "assistant", "content": "world"}

    def test_reset_clears_everything(self):
        client = FakeLLMClient([LLMResponse("r", [], 10, 5, 15, "gpt-4")])
        agent = BaseAgent("reset-test", llm_client=client)
        agent.run("go")
        agent.reset()
        assert agent.total_tokens == 0
        assert agent.total_cost == 0.0
        assert agent.history == []
        assert agent.prompt_tokens == 0

    def test_get_stats(self):
        client = FakeLLMClient([LLMResponse("ok", [], 20, 10, 30, "gpt-4")])
        agent = BaseAgent("stats", llm_client=client)
        agent.run("test")
        stats = agent.get_stats()
        assert stats["name"] == "stats"
        assert stats["total_tokens"] == 30
        assert stats["error_count"] == 0
        assert stats["history_length"] == 2


class TestToolCallingAgent:

    def setup_method(self):
        _clear_registry()

    def test_tool_calling_loop(self):
        """Agent should call tool, feed result back, and return final response."""
        responses = [
            LLMResponse(
                content="",
                tool_calls=[{
                    "id": "call_1",
                    "function": {"name": "add", "arguments": '{"a": 2, "b": 3}'},
                }],
                prompt_tokens=10, completion_tokens=5, total_tokens=15, model="gpt-4",
            ),
            LLMResponse(
                content="The answer is 5",
                tool_calls=[],
                prompt_tokens=10, completion_tokens=8, total_tokens=18, model="gpt-4",
            ),
        ]
        client = FakeLLMClient(responses)
        agent = ToolCallingAgent("tc", llm_client=client)
        add_tool = Tool("add", lambda a, b: a + b, "add", {
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        })
        agent.add_tool(add_tool)

        result = agent.run("what is 2+3?")
        assert result == "The answer is 5"

    def test_tool_calling_tracks_cost(self):
        responses = [
            LLMResponse("done", [], 20, 10, 30, "gpt-4"),
        ]
        client = FakeLLMClient(responses)
        agent = ToolCallingAgent("tc-cost", llm_client=client)
        agent.run("test")

        assert agent.total_tokens == 30
        assert agent.total_cost > 0

    def test_tool_calling_updates_history(self):
        responses = [
            LLMResponse("final", [], 5, 3, 8, "gpt-4"),
        ]
        client = FakeLLMClient(responses)
        agent = ToolCallingAgent("tc-hist", llm_client=client)
        agent.run("hello")

        assert any(m["role"] == "user" for m in agent.history)
        assert any(m["role"] == "assistant" for m in agent.history)

    def test_max_steps_exceeded(self):
        always_call = LLMResponse(
            content="",
            tool_calls=[{
                "id": "call_x",
                "function": {"name": "noop", "arguments": "{}"},
            }],
            prompt_tokens=5, completion_tokens=3, total_tokens=8, model="gpt-4",
        )
        client = FakeLLMClient([always_call] * 15)
        agent = ToolCallingAgent("tc-max", max_steps=3, llm_client=client)
        agent.add_tool(Tool("noop", lambda: "ok", "noop", {"type": "object", "properties": {}}))

        result = agent.run("loop forever")
        assert result == "Max steps exceeded"

    def test_unknown_tool_returns_error_message(self):
        responses = [
            LLMResponse(
                content="",
                tool_calls=[{
                    "id": "call_1",
                    "function": {"name": "nonexistent", "arguments": "{}"},
                }],
                prompt_tokens=5, completion_tokens=3, total_tokens=8, model="gpt-4",
            ),
            LLMResponse("ok", [], 5, 3, 8, "gpt-4"),
        ]
        client = FakeLLMClient(responses)
        agent = ToolCallingAgent("tc-unknown", llm_client=client)
        result = agent.run("try bad tool")
        assert result == "ok"


class TestLLMClientProtocol:

    def test_fake_client_satisfies_protocol(self):
        assert isinstance(FakeLLMClient(), LLMClient)
