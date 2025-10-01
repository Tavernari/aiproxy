from typing import Callable, Dict, Optional, Union, AsyncIterator, Awaitable
from ai_server_proxy.models.chat import ChatCompletionRequest, ChatCompletionResponse, CompletionChunk
from ai_server_proxy.runtime.context import RequestContext


ChatCompletionHandler = Callable[
    [ChatCompletionRequest, RequestContext],
    Awaitable[Union[ChatCompletionResponse, AsyncIterator[CompletionChunk]]]
]


class HandlerRegistry:
    def __init__(self):
        self._handlers: Dict[str, ChatCompletionHandler] = {}

    def register(self, operation: str, handler: ChatCompletionHandler):
        self._handlers[operation] = handler

    def get_handler(self, operation: str) -> Optional[ChatCompletionHandler]:
        return self._handlers.get(operation)

    def clear(self):
        self._handlers.clear()


registry = HandlerRegistry()