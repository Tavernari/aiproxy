import asyncio
from ai_server_proxy.models.chat import ChatCompletionRequest, ChatCompletionResponse, Choice, Message, Role, CompletionChunk, CompletionChunkChoice, Delta
from ai_server_proxy.models.common import Usage
from ai_server_proxy.models.model_list import Model, ModelListResponse
from ai_server_proxy.runtime.context import RequestContext
from ai_server_proxy.sdk.decorators import chat_completion_handler, models_list_handler

@chat_completion_handler()
async def real_handler(request: ChatCompletionRequest, ctx: RequestContext):
    print(request, ctx)
    if request.stream:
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
            content = "Olá! Estou aqui para ajudar. Vou terminar a live em seguida! Obrigado por assistir!"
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
                await asyncio.sleep(0.1)  # 100ms delay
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
                    message=Message(role=Role.ASSISTANT, content="Olá!"),
                    finish_reason="stop"
                )
            ],
            usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        )

@models_list_handler()
async def models_handler(ctx: RequestContext) -> ModelListResponse:
    print(ctx)
    return ModelListResponse(
        object="list",
        data=[
            Model(id="ola_model", object="model", created=1719446400, owned_by="openai")
        ]
    )