import os
os.environ.setdefault("PROXY_API_KEY", "test_key")
import pytest
from fastapi.testclient import TestClient
from ai_server_proxy.app import app
from ai_server_proxy.sdk.decorators import chat_completion_handler, models_list_handler, completion_handler
from ai_server_proxy.models import ChatCompletionResponse, Choice, Usage, Message, Role, ChatCompletionRequest, ModelListResponse, Model, CompletionRequest, CompletionResponse, CompletionChoice
from ai_server_proxy.runtime.context import RequestContext

@pytest.fixture(autouse=True)
def set_env():
    os.environ["PROXY_API_KEY"] = "test_key"
    yield
    del os.environ["PROXY_API_KEY"]

@chat_completion_handler()
async def real_handler(request: ChatCompletionRequest, ctx: RequestContext):
    if request.stream:
        from ai_server_proxy.models.chat import CompletionChunk, CompletionChunkChoice, Delta
        import asyncio
        async def stream_response():
            # First chunk with role
            yield CompletionChunk(
                id="test-id",
                created=1234567890,
                model=request.model,
                choices=[
                    CompletionChunkChoice(
                        index=0,
                        delta=Delta(role=Role.ASSISTANT),
                        finish_reason=None
                    )
                ]
            )
            # Stream content letter by letter
            content = "Hello from real handler!"
            for letter in content:
                yield CompletionChunk(
                    id="test-id",
                    created=1234567890,
                    model=request.model,
                    choices=[
                        CompletionChunkChoice(
                            index=0,
                            delta=Delta(content=letter),
                            finish_reason=None
                        )
                    ]
                )
                await asyncio.sleep(0.01)  # Short delay for test
            # Final chunk with finish_reason
            yield CompletionChunk(
                id="test-id",
                created=1234567890,
                model=request.model,
                choices=[
                    CompletionChunkChoice(
                        index=0,
                        delta=Delta(),
                        finish_reason="stop"
                    )
                ],
                usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
            )
        return stream_response()
    else:
        return ChatCompletionResponse(
            id="test-id",
            created=1234567890,
            model=request.model,
            choices=[
                Choice(
                    index=0,
                    message=Message(role=Role.ASSISTANT, content="Hello from real handler!"),
                    finish_reason="stop"
                )
            ],
            usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        )

@models_list_handler()
async def models_handler(ctx: RequestContext) -> ModelListResponse:
    return ModelListResponse(
        object="list",
        data=[
            Model(id="gpt-4o-mini", object="model", created=1719446400, owned_by="openai"),
            Model(id="gpt-5", object="model", created=1751328000, owned_by="openai")
        ]
    )

@completion_handler()
async def completion_handler_func(request: CompletionRequest, ctx: RequestContext) -> CompletionResponse:
    return CompletionResponse(
        id="cmpl-test",
        object="text_completion",
        created=1234567890,
        model=request.model,
        choices=[
            CompletionChoice(
                text="Hello from completion handler!",
                index=0,
                finish_reason="stop"
            )
        ],
        usage=Usage(prompt_tokens=5, completion_tokens=5, total_tokens=10)
    )

def test_full_integration_non_stream():
    client = TestClient(app)
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-3.5-turbo",
            "messages": [{"role": "user", "content": "Hello"}]
        },
        headers={"Authorization": "Bearer test_key"}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["id"] == "test-id"
    assert data["choices"][0]["message"]["content"] == "Hello from real handler!"
    assert "x-request-id" in response.headers
    assert response.headers["x-proxy-version"] == "0.1"


def test_models_list_integration():
    client = TestClient(app)
    response = client.get(
        "/v1/models",
        headers={"Authorization": "Bearer test_key"}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["object"] == "list"
    assert len(data["data"]) == 2
    assert data["data"][0]["id"] == "gpt-4o-mini"
    assert "x-request-id" in response.headers
    assert response.headers["x-proxy-version"] == "0.1"


def test_completions_integration():
    client = TestClient(app)
    response = client.post(
        "/v1/completions",
        json={
            "model": "text-davinci-003",
            "prompt": "Hello"
        },
        headers={"Authorization": "Bearer test_key"}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["id"] == "cmpl-test"
    assert data["choices"][0]["text"] == "Hello from completion handler!"
    assert "x-request-id" in response.headers
    assert response.headers["x-proxy-version"] == "0.1"


def test_full_integration_stream():
    client = TestClient(app)
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-3.5-turbo",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": True
        },
        headers={"Authorization": "Bearer test_key"}
    )
    assert response.status_code == 200
    assert "text/event-stream" in response.headers.get("content-type", "")
    lines = response.text.strip().split("\n")
    # Should have multiple data: lines
    data_lines = [line for line in lines if line.startswith("data: ")]
    assert len(data_lines) > 1  # At least role, some content, and finish
    # Last line should be data: [DONE]
    assert lines[-1] == "data: [DONE]"