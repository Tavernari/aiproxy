import pytest
from pydantic import ValidationError
from ai_server_proxy.models.chat import (
    ChatCompletionRequest, ChatCompletionResponse, CompletionChunk,
    Message, Role, Choice, Usage, Delta, CompletionChunkChoice, ErrorResponse, ErrorType,
    Model, ModelListResponse, CompletionRequest, CompletionResponse, CompletionChoice, Logprobs, CompletionChunkLegacy
)


def test_valid_chat_completion_request():
    data = {
        "model": "gpt-3.5-turbo",
        "messages": [
            {"role": "user", "content": "Hello, world!"}
        ]
    }
    req = ChatCompletionRequest(**data)
    assert req.model == "gpt-3.5-turbo"
    assert len(req.messages) == 1
    assert req.messages[0].role == Role.USER
    assert req.messages[0].content == "Hello, world!"


def test_invalid_role():
    data = {
        "model": "gpt-3.5-turbo",
        "messages": [
            {"role": "invalid", "content": "Hello"}
        ]
    }
    with pytest.raises(ValidationError):
        ChatCompletionRequest(**data)


def test_missing_required_fields():
    data = {"messages": [{"role": "user", "content": "Hello"}]}
    with pytest.raises(ValidationError):
        ChatCompletionRequest(**data)


def test_message_with_tool_call_id():
    data = {
        "model": "gpt-3.5-turbo",
        "messages": [
            {"role": "tool", "content": "Result", "tool_call_id": "123"}
        ]
    }
    req = ChatCompletionRequest(**data)
    assert req.messages[0].tool_call_id == "123"


def test_request_with_optional_fields():
    data = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 100,
        "temperature": 0.5,
        "stream": True
    }
    req = ChatCompletionRequest(**data)
    assert req.max_tokens == 100
    assert req.temperature == 0.5
    assert req.stream is True


def test_chat_completion_response():
    data = {
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "created": 1677652288,
        "model": "gpt-3.5-turbo",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello!"},
                "finish_reason": "stop"
            }
        ],
        "usage": {
            "prompt_tokens": 9,
            "completion_tokens": 12,
            "total_tokens": 21
        }
    }
    resp = ChatCompletionResponse(**data)
    assert resp.id == "chatcmpl-123"
    assert resp.choices[0].message.content == "Hello!"


def test_completion_chunk():
    data = {
        "id": "chatcmpl-123",
        "object": "chat.completion.chunk",
        "created": 1677652288,
        "model": "gpt-3.5-turbo",
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": "Hello"},
                "finish_reason": None
            }
        ]
    }
    chunk = CompletionChunk(**data)
    assert chunk.choices[0].delta.content == "Hello"


def test_error_response():
    data = {
        "error": {
            "type": "auth_error",
            "message": "Invalid key",
            "request_id": "req-123",
            "provider": "openai"
        }
    }
    err = ErrorResponse(**data)
    assert err.error["type"] == "auth_error"


def test_model():
    data = {
        "id": "gpt-4o-mini",
        "object": "model",
        "created": 1719446400,
        "owned_by": "openai"
    }
    model = Model(**data)
    assert model.id == "gpt-4o-mini"
    assert model.object == "model"


def test_model_list_response():
    data = {
        "object": "list",
        "data": [
            {
                "id": "gpt-4o-mini",
                "object": "model",
                "created": 1719446400,
                "owned_by": "openai"
            }
        ]
    }
    resp = ModelListResponse(**data)
    assert resp.object == "list"
    assert len(resp.data) == 1
    assert resp.data[0].id == "gpt-4o-mini"


def test_completion_request():
    data = {
        "model": "text-davinci-003",
        "prompt": "Hello world"
    }
    req = CompletionRequest(**data)
    assert req.model == "text-davinci-003"
    assert req.prompt == "Hello world"


def test_completion_response():
    data = {
        "id": "cmpl-abc123",
        "object": "text_completion",
        "created": 1677858242,
        "model": "text-davinci-003",
        "choices": [
            {
                "text": "Hello world",
                "index": 0,
                "finish_reason": "stop"
            }
        ],
        "usage": {
            "prompt_tokens": 5,
            "completion_tokens": 2,
            "total_tokens": 7
        }
    }
    resp = CompletionResponse(**data)
    assert resp.id == "cmpl-abc123"
    assert resp.choices[0].text == "Hello world"


def test_completion_chunk_legacy():
    data = {
        "id": "cmpl-abc123",
        "object": "text_completion.chunk",
        "created": 1677858242,
        "model": "text-davinci-003",
        "choices": [
            {
                "text": "He",
                "index": 0,
                "finish_reason": None
            }
        ]
    }
    chunk = CompletionChunkLegacy(**data)
    assert chunk.choices[0].text == "He"