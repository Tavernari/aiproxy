import os
os.environ.setdefault("PROXY_API_KEY", "test_key")
import pytest
from fastapi.testclient import TestClient
from ai_server_proxy.app import app
from ai_server_proxy.sdk.decorators import chat_completion_handler
from ai_server_proxy.models.chat import ChatCompletionResponse, Choice, Usage, Message, Role, ChatCompletionRequest
from ai_server_proxy.runtime.context import RequestContext

@pytest.fixture(autouse=True)
def set_env():
    os.environ["PROXY_API_KEY"] = "test_key"
    yield
    del os.environ["PROXY_API_KEY"]

@chat_completion_handler()
async def real_handler(request: ChatCompletionRequest, ctx: RequestContext) -> ChatCompletionResponse:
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

def test_full_integration_non_stream():
    client = TestClient(app)
    response = client.post(
        "/v1/openai/chat/completions",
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