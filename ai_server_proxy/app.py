from fastapi import FastAPI, HTTPException, Request, Header
from fastapi.responses import JSONResponse, StreamingResponse
import uuid
from typing import Optional
from ai_server_proxy.models import ChatCompletionRequest, ModelListResponse, CompletionRequest, CompletionResponse, CompletionChunkLegacy, ErrorResponse, ErrorType
from ai_server_proxy.runtime.context import RequestContext
from ai_server_proxy.sdk.registry import registry
from ai_server_proxy.settings import get_settings
import ai_server_proxy.test
app = FastAPI(title="AI Proxy", version="0.1")

@app.get("/healthz")
def healthz():
    return {"status": "ok"}

async def _handle_chat_completion(body: ChatCompletionRequest, request: Request, x_end_user_id: Optional[str]):
    # Limits
    settings = get_settings()
    if settings.max_max_tokens and body.max_tokens and body.max_tokens > settings.max_max_tokens:
        error = ErrorResponse(error={
            "type": ErrorType.VALIDATION_ERROR,
            "message": f"max_tokens {body.max_tokens} exceeds limit {settings.max_max_tokens}",
            "request_id": "",
            "provider": ""
        })
        raise HTTPException(400, detail=error.model_dump())

    # Get handler
    handler = registry.get_chat_handler("chat.completions")
    if not handler:
        error = ErrorResponse(error={
            "type": ErrorType.PROVIDER_ERROR,
            "message": f"no handler for chat completions",
            "request_id": "",
            "provider": ""
        })
        raise HTTPException(400, detail=error.model_dump())

    # Context
    request_id = str(uuid.uuid4())
    ctx = RequestContext(request_id=request_id, provider="", tenant_id=x_end_user_id, headers=dict(request.headers))

    # Call handler
    try:
        result = await handler(body, ctx)
        headers = {"x-request-id": request_id, "x-proxy-version": "0.1"}
        if body.stream:
            if hasattr(result, '__aiter__'):
                async def generate():
                    async for chunk in result:
                        yield f"data: {chunk.model_dump_json()}\n\n"
                    yield "data: [DONE]\n\n"
                return StreamingResponse(generate(), media_type="text/event-stream", headers=headers)
            else:
                raise HTTPException(500, "Handler does not support streaming")
        else:
            return JSONResponse(result.model_dump(), headers=headers)
    except Exception as e:
        error = ErrorResponse(error={
            "type": ErrorType.INTERNAL_ERROR,
            "message": str(e),
            "request_id": request_id,
            "provider": ""
        })
        raise HTTPException(500, detail=error.model_dump())



@app.post("/v1/chat/completions")
async def chat_completions(
    body: ChatCompletionRequest,
    request: Request,
    authorization: Optional[str] = Header(None, alias="Authorization"),
    x_end_user_id: Optional[str] = Header(None, alias="X-End-User-Id"),
):
    # Auth
    settings = get_settings()
    if not authorization or not authorization.startswith("Bearer "):
        error = ErrorResponse(error={
            "type": ErrorType.AUTH_ERROR,
            "message": "Invalid authorization header",
            "request_id": "",
            "provider": ""
        })
        raise HTTPException(401, detail=error.model_dump())
    token = authorization[7:]

    return await _handle_chat_completion(body, request, x_end_user_id)


async def _handle_models_list(request: Request, x_end_user_id: Optional[str]):
    # Get handler
    handler = registry.get_models_handler()
    if not handler:
        error = ErrorResponse(error={
            "type": ErrorType.PROVIDER_ERROR,
            "message": f"no handler for models list",
            "request_id": "",
            "provider": ""
        })
        raise HTTPException(400, detail=error.model_dump())

    # Context
    request_id = str(uuid.uuid4())
    ctx = RequestContext(request_id=request_id, provider="", tenant_id=x_end_user_id, headers=dict(request.headers))

    # Call handler
    try:
        result = await handler(ctx)
        headers = {"x-request-id": request_id, "x-proxy-version": "0.1"}
        return JSONResponse(result.model_dump(), headers=headers)
    except Exception as e:
        error = ErrorResponse(error={
            "type": ErrorType.INTERNAL_ERROR,
            "message": str(e),
            "request_id": request_id,
            "provider": ""
        })
        raise HTTPException(500, detail=error.model_dump())





@app.get("/v1/models")
async def models_list(
    request: Request,
    authorization: Optional[str] = Header(None, alias="Authorization"),
    x_end_user_id: Optional[str] = Header(None, alias="X-End-User-Id"),
):
    # Auth
    settings = get_settings()
    if not authorization or not authorization.startswith("Bearer "):
        error = ErrorResponse(error={
            "type": ErrorType.AUTH_ERROR,
            "message": "Invalid authorization header",
            "request_id": "",
            "provider": ""
        })
        raise HTTPException(401, detail=error.model_dump())
    token = authorization[7:]

    return await _handle_models_list(request, x_end_user_id)


async def _handle_completion(body: CompletionRequest, request: Request, x_end_user_id: Optional[str]):
    # Get handler
    handler = registry.get_completion_handler()
    if not handler:
        error = ErrorResponse(error={
            "type": ErrorType.PROVIDER_ERROR,
            "message": f"no handler for completions",
            "request_id": "",
            "provider": ""
        })
        raise HTTPException(400, detail=error.model_dump())

    # Context
    request_id = str(uuid.uuid4())
    ctx = RequestContext(request_id=request_id, provider="", tenant_id=x_end_user_id, headers=dict(request.headers))

    # Call handler
    try:
        result = await handler(body, ctx)
        headers = {"x-request-id": request_id, "x-proxy-version": "0.1"}
        if body.stream:
            if hasattr(result, '__aiter__'):
                async def generate():
                    async for chunk in result:
                        yield f"data: {chunk.model_dump_json()}\n\n"
                    yield "data: [DONE]\n\n"
                return StreamingResponse(generate(), media_type="text/event-stream", headers=headers)
            else:
                raise HTTPException(500, "Handler does not support streaming")
        else:
            return JSONResponse(result.model_dump(), headers=headers)
    except Exception as e:
        error = ErrorResponse(error={
            "type": ErrorType.INTERNAL_ERROR,
            "message": str(e),
            "request_id": request_id,
            "provider": ""
        })
        raise HTTPException(500, detail=error.model_dump())





@app.post("/v1/completions")
async def completions(
    body: CompletionRequest,
    request: Request,
    authorization: Optional[str] = Header(None, alias="Authorization"),
    x_end_user_id: Optional[str] = Header(None, alias="X-End-User-Id"),
):
    # Auth
    settings = get_settings()
    if not authorization or not authorization.startswith("Bearer "):
        error = ErrorResponse(error={
            "type": ErrorType.AUTH_ERROR,
            "message": "Invalid authorization header",
            "request_id": "",
            "provider": ""
        })
        raise HTTPException(401, detail=error.model_dump())
    token = authorization[7:]

    return await _handle_completion(body, request, x_end_user_id)