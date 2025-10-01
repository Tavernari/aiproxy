from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field, ConfigDict
from enum import Enum


class Role(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class ImageURL(BaseModel):
    url: str = Field(..., format="uri")
    detail: Optional[str] = Field(None, enum=["low", "high", "auto"])


class TextPart(BaseModel):
    type: str = Field(..., const="text")
    text: str


class ImagePart(BaseModel):
    type: str = Field(..., const="image_url")
    image_url: ImageURL


Content = Union[str, List[Union[TextPart, ImagePart]]]


class ToolDefinition(BaseModel):
    type: str = Field(..., const="function")
    function: Dict[str, Any]  # name, description, parameters


ToolChoice = Union[str, Dict[str, Any]]  # "auto", "none", or {type: "function", function: {name}}


class ToolCall(BaseModel):
    id: str
    type: str = Field(..., const="function")
    function: Dict[str, Any]  # name, arguments (string)


class Message(BaseModel):
    model_config = ConfigDict(extra='allow')

    role: Role
    content: Optional[Content] = None
    name: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = None


class ResponseFormat(BaseModel):
    __root__: Union[Dict[str, Any], Dict[str, Any]]  # json_object or json_schema


class StreamOptions(BaseModel):
    include_usage: Optional[bool] = None


FunctionCall = Union[str, Dict[str, Any]]  # deprecated


class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[Message]
    max_tokens: Optional[int] = Field(None, ge=1)
    temperature: Optional[float] = Field(None, ge=0, le=2)
    top_p: Optional[float] = Field(None, ge=0, le=1)
    n: Optional[int] = Field(None, ge=1)
    stop: Optional[Union[str, List[str]]] = None
    presence_penalty: Optional[float] = Field(None, ge=-2, le=2)
    frequency_penalty: Optional[float] = Field(None, ge=-2, le=2)
    logit_bias: Optional[Dict[str, float]] = None  # keys str, values -100 to 100
    seed: Optional[int] = None
    user: Optional[str] = None
    tools: Optional[List[ToolDefinition]] = None
    tool_choice: Optional[ToolChoice] = None
    parallel_tool_calls: Optional[bool] = None
    response_format: Optional[ResponseFormat] = None
    stream: bool = False
    stream_options: Optional[StreamOptions] = None
    function_call: Optional[FunctionCall] = None  # deprecated
    extra_params: Optional[Dict[str, Any]] = None


class Choice(BaseModel):
    model_config = ConfigDict(extra='allow')

    index: int = Field(..., ge=0)
    message: Message
    finish_reason: Optional[str] = Field(None, enum=["stop", "length", "tool_calls", "content_filter", "error", "other"])
    logprobs: Optional[Dict[str, Any]] = None


class Usage(BaseModel):
    model_config = ConfigDict(extra='allow')

    prompt_tokens: int = Field(..., ge=0)
    completion_tokens: int = Field(..., ge=0)
    total_tokens: int = Field(..., ge=0)


class ChatCompletionResponse(BaseModel):
    model_config = ConfigDict(extra='allow')

    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[Choice]
    usage: Usage
    system_fingerprint: Optional[str] = None


class DeltaToolCall(BaseModel):
    index: Optional[int] = None
    id: Optional[str] = None
    type: Optional[str] = Field(None, const="function")
    function: Optional[Dict[str, Any]] = None  # name, arguments


class Delta(BaseModel):
    model_config = ConfigDict(extra='allow')

    role: Optional[Role] = None
    content: Optional[Union[str, List[Union[TextPart, ImagePart]]]] = None
    tool_calls: Optional[List[DeltaToolCall]] = None


class CompletionChunkChoice(BaseModel):
    model_config = ConfigDict(extra='allow')

    index: int = Field(..., ge=0)
    delta: Delta
    finish_reason: Optional[Union[str, type(None)]] = Field(None, enum=["stop", "length", "tool_calls", "content_filter", "error", None])
    logprobs: Optional[Dict[str, Any]] = None


class CompletionChunk(BaseModel):
    model_config = ConfigDict(extra='allow')

    id: str
    object: str = "chat.completion.chunk"
    created: int
    model: str
    choices: List[CompletionChunkChoice]
    usage: Optional[Usage] = None


class ErrorType(str, Enum):
    AUTH_ERROR = "auth_error"
    VALIDATION_ERROR = "validation_error"
    PROVIDER_ERROR = "provider_error"
    RATE_LIMIT = "rate_limit"
    CAPABILITY_UNSUPPORTED = "capability_unsupported"
    INTERNAL_ERROR = "internal_error"


class Model(BaseModel):
    model_config = ConfigDict(extra='allow')

    id: str
    object: str = Field(..., const="model")
    created: Optional[int] = None
    owned_by: Optional[str] = None
    permission: Optional[List[Dict[str, Any]]] = None
    permissions: Optional[List[Dict[str, Any]]] = None
    root: Optional[str] = None
    parent: Optional[str] = None
    archived: Optional[bool] = None
    capabilities: Optional[Dict[str, Any]] = None
    status: Optional[str] = None
    aliases: Optional[List[str]] = None
    tags: Optional[List[str]] = None


class ModelListResponse(BaseModel):
    model_config = ConfigDict(extra='allow')

    object: str = Field(..., const="list")
    data: List[Model]


class Logprobs(BaseModel):
    model_config = ConfigDict(extra='allow')

    tokens: Optional[List[str]] = None
    token_logprobs: Optional[List[Optional[float]]] = None
    top_logprobs: Optional[List[Optional[Dict[str, float]]]] = None
    text_offset: Optional[List[int]] = None


class CompletionChoice(BaseModel):
    model_config = ConfigDict(extra='allow')

    text: str
    index: int = Field(..., ge=0)
    logprobs: Optional[Logprobs] = None
    finish_reason: Optional[str] = Field(None, enum=["stop", "length", "content_filter", None])


class CompletionChoiceChunk(BaseModel):
    model_config = ConfigDict(extra='allow')

    text: Optional[str] = None
    index: int = Field(..., ge=0)
    logprobs: Optional[Dict[str, Any]] = None
    finish_reason: Optional[str] = None


class CompletionRequest(BaseModel):
    model: str
    prompt: Union[str, List[str]]
    suffix: Optional[str] = None
    max_tokens: Optional[int] = Field(None, ge=1)
    temperature: Optional[float] = Field(None, ge=0, le=2)
    top_p: Optional[float] = Field(None, ge=0, le=1)
    n: Optional[int] = Field(None, ge=1)
    stream: bool = False
    logprobs: Optional[int] = Field(None, ge=0)
    echo: Optional[bool] = None
    stop: Optional[Union[str, List[str]]] = None
    presence_penalty: Optional[float] = Field(None, ge=-2, le=2)
    frequency_penalty: Optional[float] = Field(None, ge=-2, le=2)
    best_of: Optional[int] = Field(None, ge=1)
    logit_bias: Optional[Dict[str, float]] = None  # values -100 to 100
    user: Optional[str] = None
    extra_params: Optional[Dict[str, Any]] = None


class CompletionResponse(BaseModel):
    model_config = ConfigDict(extra='allow')

    id: str
    object: str = Field(..., const="text_completion")
    created: int
    model: str
    choices: List[CompletionChoice]
    usage: Optional[Usage] = None


class CompletionChunkLegacy(BaseModel):
    model_config = ConfigDict(extra='allow')

    id: str
    object: str = Field(..., enum=["text_completion", "text_completion.chunk"])
    created: int
    model: str
    choices: List[CompletionChoiceChunk]


class ErrorResponse(BaseModel):
    error: Dict[str, Any]  # As per spec: type, message, request_id, provider, code