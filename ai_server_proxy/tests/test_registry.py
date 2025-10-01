import pytest
from ai_server_proxy.sdk.registry import HandlerRegistry


def test_register_and_get_handler():
    registry = HandlerRegistry()
    def dummy_handler(request, ctx):
        pass
    registry.register("chat.completions", dummy_handler)
    handler = registry.get_handler("chat.completions")
    assert handler == dummy_handler


def test_get_nonexistent_handler():
    registry = HandlerRegistry()
    handler = registry.get_handler("chat.completions")
    assert handler is None


def test_register_multiple_operations():
    registry = HandlerRegistry()
    def handler1(request, ctx):
        pass
    def handler2(request, ctx):
        pass
    registry.register("chat.completions", handler1)
    registry.register("embeddings", handler2)
    assert registry.get_handler("chat.completions") == handler1
    assert registry.get_handler("embeddings") == handler2