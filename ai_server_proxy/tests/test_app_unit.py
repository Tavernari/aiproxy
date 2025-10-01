import os
os.environ["PROXY_API_KEY"] = "test_key"
import pytest
from fastapi.testclient import TestClient
from ai_server_proxy.app import app
from ai_server_proxy.sdk.registry import registry

client = TestClient(app)

@pytest.fixture
def set_env():
    os.environ["PROXY_API_KEY"] = "test_key"
    yield
    del os.environ["PROXY_API_KEY"]

def test_healthz():
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_missing_auth():
    os.environ["PROXY_API_KEY"] = "test_key"
    response = client.post("/v1/openai/chat/completions", json={"model": "gpt", "messages": [{"role": "user", "content": "hi"}]})
    assert response.status_code == 401
    assert "auth_error" in response.json()["detail"]["error"]["type"]

def test_invalid_auth():
    os.environ["PROXY_API_KEY"] = "test_key"
    response = client.post("/v1/openai/chat/completions", json={"model": "gpt", "messages": [{"role": "user", "content": "hi"}]}, headers={"Authorization": "Bearer invalid"})
    assert response.status_code == 401

def test_no_handler():
    os.environ["PROXY_API_KEY"] = "test_key"
    registry.clear()
    response = client.post("/v1/openai/chat/completions", json={"model": "gpt", "messages": [{"role": "user", "content": "hi"}]}, headers={"Authorization": "Bearer test_key"})
    assert response.status_code == 400
    assert "provider_error" in response.json()["detail"]["error"]["type"]

def test_missing_provider_header():
    os.environ["PROXY_API_KEY"] = "test_key"
    response = client.post("/v1/chat/completions", json={"model": "gpt", "messages": [{"role": "user", "content": "hi"}]}, headers={"Authorization": "Bearer test_key"})
    assert response.status_code == 400
    assert "validation_error" in response.json()["detail"]["error"]["type"]

def test_limits_exceeded():
    os.environ["PROXY_API_KEY"] = "test_key"
    os.environ["MAX_MAX_TOKENS"] = "10"
    response = client.post("/v1/openai/chat/completions", json={"model": "gpt", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 20}, headers={"Authorization": "Bearer test_key"})
    assert response.status_code == 400
    assert "validation_error" in response.json()["detail"]["error"]["type"]
    del os.environ["MAX_MAX_TOKENS"]

def test_invalid_request_body():
    response = client.post("/v1/openai/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]}, headers={"Authorization": "Bearer test_key"})
    assert response.status_code == 422  # Pydantic validation error