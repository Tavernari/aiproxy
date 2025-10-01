from typing import Any, Dict, List, Optional, Union, Literal
from pydantic import BaseModel, Field, ConfigDict, RootModel
from enum import Enum

from .common import Usage


class Role(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class ImageURL(BaseModel):
    url: str = Field(..., format="uri")
    detail: Optional[Union[Literal["low"], Literal["high"], Literal["auto"]]] = None


class TextPart(BaseModel):
    type: Literal["text"]
    text: str


class ImagePart(BaseModel):
    type: Literal["image_url"]
    image_url: ImageURL


Content = Union[str, List[Union[TextPart, ImagePart]]]


class ToolDefinition(BaseModel):
    type: Literal["function"]
    function: Dict[str, Any]  # name, description, parameters


ToolChoice = Union[str, Dict[str, Any]]  # "auto", "none", or {type: "function", function: {name}}


class ToolCall(BaseModel):
    id: str
    type: Literal["function"]
    function: Dict[str, Any]  # name, arguments (string)


class Message(BaseModel):
    model_config = ConfigDict(extra='allow')

    role: Role
    content: Optional[Content] = None
    name: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = None


class ResponseFormat(RootModel[Union[Dict[str, Any], Dict[str, Any]]]):
    pass  # json_object or json_schema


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
    finish_reason: Optional[Union[Literal["stop"], Literal["length"], Literal["tool_calls"], Literal["content_filter"], Literal["error"], Literal["other"]]] = None
    logprobs: Optional[Dict[str, Any]] = None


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
    type: Optional[Literal["function"]] = None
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
    finish_reason: Optional[Union[Literal["stop"], Literal["length"], Literal["tool_calls"], Literal["content_filter"], Literal["error"]]] = None
    logprobs: Optional[Dict[str, Any]] = None


class CompletionChunk(BaseModel):
    model_config = ConfigDict(extra='allow')

    id: str
    object: str = "chat.completion.chunk"
    created: int
    model: str
    choices: List[CompletionChunkChoice]
    usage: Optional[Usage] = None