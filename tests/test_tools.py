"""
Tests for Tool, tool decorator, and ToolRegistry — including the shared-state bug fix.
"""
from src.tools.tool_base import Tool, ToolRegistry, tool


class TestToolRegistry:

    def test_registry_instances_are_independent(self):
        """The shared class-variable bug should be fixed — each registry is isolated."""
        r1 = ToolRegistry()
        r2 = ToolRegistry()

        dummy = Tool("dummy", lambda: None, "a tool", {"type": "object", "properties": {}})
        r1.register(dummy)

        assert r1.get("dummy") is not None
        assert r2.get("dummy") is None, "r2 must NOT see r1's tools"

    def test_register_and_list(self):
        reg = ToolRegistry()
        t = Tool("greet", lambda name: f"hi {name}", "say hi", {"type": "object", "properties": {}})
        reg.register(t)
        assert len(reg.list_tools()) == 1
        assert reg.get("greet") is t

    def test_clear(self):
        reg = ToolRegistry()
        t = Tool("tmp", lambda: None, "", {"type": "object", "properties": {}})
        reg.register(t)
        reg.clear()
        assert len(reg.list_tools()) == 0

    def test_clear_does_not_affect_other_instances(self):
        r1 = ToolRegistry()
        r2 = ToolRegistry()

        r1.register(Tool("a", lambda: None, "", {"type": "object", "properties": {}}))
        r2.register(Tool("b", lambda: None, "", {"type": "object", "properties": {}}))

        r1.clear()
        assert r2.get("b") is not None


class TestTool:

    def test_run_tracks_call_count(self):
        t = Tool("add", lambda x, y: x + y, "add", {"type": "object", "properties": {}})
        t.run(x=1, y=2)
        t.run(x=3, y=4)
        assert t.call_count == 2

    def test_run_returns_result(self):
        t = Tool("echo", lambda msg: msg, "echo", {"type": "object", "properties": {}})
        assert t.run(msg="hello") == "hello"

    def test_avg_latency_zero_when_no_calls(self):
        t = Tool("noop", lambda: None, "", {"type": "object", "properties": {}})
        assert t.avg_latency == 0.0

    def test_to_schema(self):
        t = Tool("search", lambda q: q, "search stuff", {
            "type": "object",
            "properties": {"q": {"type": "string"}},
            "required": ["q"],
        })
        schema = t.to_schema()
        assert schema["type"] == "function"
        assert schema["function"]["name"] == "search"


class TestToolDecorator:

    def test_decorator_creates_tool(self):
        @tool(name="add_numbers", description="Add two ints")
        def add(a: int, b: int) -> int:
            return a + b

        assert isinstance(add, Tool)
        assert add.name == "add_numbers"
        assert add.run(a=2, b=3) == 5

    def test_decorator_schema_has_required_params(self):
        @tool(description="greet")
        def greet(name: str, greeting: str = "hello") -> str:
            return f"{greeting}, {name}"

        schema = greet.parameters
        assert "name" in schema["required"]
        assert "greeting" not in schema["required"]

    def test_decorator_uses_function_name_when_no_name_given(self):
        @tool(description="identity")
        def my_func(x: str) -> str:
            return x

        assert my_func.name == "my_func"
