"""
Base agent implementation with LLM client abstraction and thread-safe registry.
"""
import time
import json
import logging
import threading
from typing import Any, Optional, List, Dict

from src.llm.client import LLMClient, LLMResponse, OpenAIClient, CostTracker

logger = logging.getLogger(__name__)

_agent_registry: Dict[str, "BaseAgent"] = {}
_lock = threading.Lock()


def get_agent(name: str) -> Optional["BaseAgent"]:
    with _lock:
        return _agent_registry.get(name)


class BaseAgent:
    def __init__(
        self,
        name: str,
        model: str = "gpt-4",
        max_retries: int = 3,
        api_key: Optional[str] = None,
        temperature: float = 0.7,
        timeout: int = 30,
        llm_client: Optional[LLMClient] = None,
    ):
        self.name = name
        self.model = model
        self.max_retries = max_retries
        self.temperature = temperature
        self.timeout = timeout
        self.history: List[Dict[str, Any]] = []
        self.tools: List[Any] = []
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.total_cost = 0.0
        self.errors: List[str] = []
        self._running = False
        self._cost_tracker = CostTracker()

        if llm_client is not None:
            self._client = llm_client
        elif api_key is not None:
            self._client = OpenAIClient(api_key=api_key)
        else:
            self._client = None  # type: ignore[assignment]

        with _lock:
            _agent_registry[name] = self

    def add_tool(self, tool: Any) -> None:
        self.tools.append(tool)

    def run(self, user_input: str) -> str:
        self._running = True
        messages = [{"role": "user", "content": user_input}]
        self.history.extend(messages)

        for attempt in range(self.max_retries):
            try:
                response = self._call_llm(messages)
                self._running = False
                return response
            except Exception as e:
                logger.error(f"Attempt {attempt + 1}/{self.max_retries} failed: {e}")
                self.errors.append(str(e))
                time.sleep(2 ** attempt)

        self._running = False
        return "Agent failed after retries"

    def _call_llm(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict]] = None,
    ) -> str:
        tool_schemas = tools or (
            [t.to_schema() for t in self.tools] if self.tools else None
        )

        resp: LLMResponse = self._client.complete(
            messages=messages,
            model=self.model,
            temperature=self.temperature,
            timeout=self.timeout,
            tools=tool_schemas if tool_schemas else None,
        )

        self._track_usage(resp)
        self.history.append({"role": "assistant", "content": resp.content})
        return resp.content

    def _call_llm_with_tools(
        self, messages: List[Dict[str, Any]]
    ) -> tuple[str, list]:
        tool_schemas = [t.to_schema() for t in self.tools] if self.tools else None

        resp: LLMResponse = self._client.complete(
            messages=messages,
            model=self.model,
            temperature=self.temperature,
            timeout=self.timeout,
            tools=tool_schemas,
        )

        self._track_usage(resp)
        return resp.content, resp.tool_calls

    def _track_usage(self, resp: LLMResponse) -> None:
        self.prompt_tokens += resp.prompt_tokens
        self.completion_tokens += resp.completion_tokens
        self.total_tokens += resp.total_tokens
        self.total_cost += self._cost_tracker.estimate(
            resp.model or self.model, resp.prompt_tokens, resp.completion_tokens
        )

    def reset(self) -> None:
        self.history = []
        self.errors = []
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.total_cost = 0.0

    def get_stats(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "total_cost": self.total_cost,
            "error_count": len(self.errors),
            "history_length": len(self.history),
        }


class ToolCallingAgent(BaseAgent):

    def __init__(self, *args, max_steps: int = 10, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_steps = max_steps

    def run(self, user_input: str) -> str:
        self._running = True
        messages: List[Dict[str, Any]] = [{"role": "user", "content": user_input}]
        self.history.append({"role": "user", "content": user_input})

        for _ in range(self.max_steps):
            response_text, tool_calls = self._call_llm_with_tools(messages)

            if not tool_calls:
                self._running = False
                self.history.append({"role": "assistant", "content": response_text})
                return response_text

            messages.append({
                "role": "assistant",
                "content": response_text,
                "tool_calls": tool_calls,
            })
            self.history.append({
                "role": "assistant",
                "content": response_text,
                "tool_calls": tool_calls,
            })

            for tc in tool_calls:
                tool_name = tc["function"]["name"]
                tool_args = json.loads(tc["function"]["arguments"])
                result = self._execute_tool(tool_name, tool_args)
                tool_msg = {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": str(result),
                }
                messages.append(tool_msg)
                self.history.append(tool_msg)

        self._running = False
        return "Max steps exceeded"

    def _execute_tool(self, name: str, args: dict) -> Any:
        for tool in self.tools:
            if tool.name == name:
                try:
                    return tool.run(**args)
                except Exception as e:
                    return f"Tool error: {e}"
        return f"Unknown tool: {name}"
