import pytest
from ai_server_proxy.sdk.registry import HandlerRegistry
from ai_server_proxy.models import ChatCompletionResponse


def test_register_and_get_handler():
    registry = HandlerRegistry()
    async def dummy_handler(request, ctx):
        return ChatCompletionResponse(id="test", created=0, model="test", choices=[], usage=None)
    registry.register_chat("chat.completions", dummy_handler)
    handler = registry.get_chat_handler("chat.completions")
    assert handler == dummy_handler


def test_get_nonexistent_handler():
    registry = HandlerRegistry()
    handler = registry.get_chat_handler("chat.completions")
    assert handler is None


def test_register_multiple_operations():
    registry = HandlerRegistry()
    async def handler1(request, ctx):
        return ChatCompletionResponse(id="test", created=0, model="test", choices=[], usage=None)
    async def handler2(request, ctx):
        return ChatCompletionResponse(id="test", created=0, model="test", choices=[], usage=None)
    registry.register_chat("chat.completions", handler1)
    registry.register_chat("embeddings", handler2)
    assert registry.get_chat_handler("chat.completions") == handler1
    assert registry.get_chat_handler("embeddings") == handler2