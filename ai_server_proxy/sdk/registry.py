from typing import Callable, Dict, Optional, Union, AsyncIterator, Awaitable
from ai_server_proxy.models.chat import ChatCompletionRequest, ChatCompletionResponse, CompletionChunk, ModelListResponse, CompletionRequest, CompletionResponse, CompletionChunkLegacy
from ai_server_proxy.runtime.context import RequestContext


ChatCompletionHandler = Callable[
    [ChatCompletionRequest, RequestContext],
    Awaitable[Union[ChatCompletionResponse, AsyncIterator[CompletionChunk]]]
]

ModelsListHandler = Callable[
    [RequestContext],
    Awaitable[ModelListResponse]
]

CompletionHandler = Callable[
    [CompletionRequest, RequestContext],
    Awaitable[Union[CompletionResponse, AsyncIterator[CompletionChunkLegacy]]]
]


class HandlerRegistry:
    def __init__(self):
        self._chat_handlers: Dict[str, ChatCompletionHandler] = {}
        self._models_handler: Optional[ModelsListHandler] = None
        self._completion_handler: Optional[CompletionHandler] = None

    def register_chat(self, operation: str, handler: ChatCompletionHandler):
        self._chat_handlers[operation] = handler

    def register_models(self, handler: ModelsListHandler):
        self._models_handler = handler

    def register_completion(self, handler: CompletionHandler):
        self._completion_handler = handler

    def get_chat_handler(self, operation: str) -> Optional[ChatCompletionHandler]:
        return self._chat_handlers.get(operation)

    def get_models_handler(self) -> Optional[ModelsListHandler]:
        return self._models_handler

    def get_completion_handler(self) -> Optional[CompletionHandler]:
        return self._completion_handler

    def clear(self):
        self._chat_handlers.clear()
        self._models_handler = None
        self._completion_handler = None


registry = HandlerRegistry()