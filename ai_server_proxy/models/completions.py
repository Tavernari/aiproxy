from typing import Any, Dict, List, Optional, Union, Literal
from pydantic import BaseModel, Field, ConfigDict

from .common import Logprobs, Usage


class CompletionChoice(BaseModel):
    model_config = ConfigDict(extra='allow')

    text: str
    index: int = Field(..., ge=0)
    logprobs: Optional[Logprobs] = None
    finish_reason: Optional[Union[Literal["stop"], Literal["length"], Literal["content_filter"]]] = None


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
    object: Literal["text_completion"]
    created: int
    model: str
    choices: List[CompletionChoice]
    usage: Optional[Usage] = None


class CompletionChunkLegacy(BaseModel):
    model_config = ConfigDict(extra='allow')

    id: str
    object: Union[Literal["text_completion"], Literal["text_completion.chunk"]]
    created: int
    model: str
    choices: List[CompletionChoiceChunk]