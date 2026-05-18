"""
LLM client abstraction — decouples agent logic from any specific provider.

Supports OpenAI out of the box; new providers only need to implement the
LLMClient protocol.
"""
import requests
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable
from dataclasses import dataclass, field


@dataclass(frozen=True)
class LLMResponse:
    content: str
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    model: str = ""


@runtime_checkable
class LLMClient(Protocol):

    def complete(
        self,
        messages: List[Dict[str, Any]],
        model: str,
        temperature: float,
        timeout: int,
        tools: Optional[List[Dict]] = None,
    ) -> LLMResponse: ...


PRICING_PER_TOKEN: Dict[str, Dict[str, float]] = {
    "gpt-4": {"prompt": 0.03 / 1000, "completion": 0.06 / 1000},
    "gpt-4-turbo": {"prompt": 0.01 / 1000, "completion": 0.03 / 1000},
    "gpt-4o": {"prompt": 0.005 / 1000, "completion": 0.015 / 1000},
    "gpt-3.5-turbo": {"prompt": 0.0005 / 1000, "completion": 0.0015 / 1000},
}

DEFAULT_RATE = {"prompt": 0.00001, "completion": 0.00003}


class CostTracker:

    def __init__(self, pricing: Optional[Dict[str, Dict[str, float]]] = None):
        self._pricing = pricing or PRICING_PER_TOKEN

    def estimate(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        rates = self._pricing.get(model, DEFAULT_RATE)
        return (
            prompt_tokens * rates["prompt"]
            + completion_tokens * rates["completion"]
        )


class OpenAIClient:

    def __init__(self, api_key: str, base_url: str = "https://api.openai.com/v1"):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")

    def complete(
        self,
        messages: List[Dict[str, Any]],
        model: str,
        temperature: float,
        timeout: int,
        tools: Optional[List[Dict]] = None,
    ) -> LLMResponse:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = tools

        r = requests.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=payload,
            timeout=timeout,
        )
        r.raise_for_status()
        data = r.json()

        msg = data["choices"][0]["message"]
        usage = data.get("usage", {})

        return LLMResponse(
            content=msg.get("content", "") or "",
            tool_calls=msg.get("tool_calls", []),
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            total_tokens=usage.get("total_tokens", 0),
            model=data.get("model", model),
        )
