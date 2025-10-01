from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, ConfigDict
from enum import Enum


class Usage(BaseModel):
    model_config = ConfigDict(extra='allow')

    prompt_tokens: int = Field(..., ge=0)
    completion_tokens: int = Field(..., ge=0)
    total_tokens: int = Field(..., ge=0)


class Logprobs(BaseModel):
    model_config = ConfigDict(extra='allow')

    tokens: Optional[List[str]] = None
    token_logprobs: Optional[List[Optional[float]]] = None
    top_logprobs: Optional[List[Optional[Dict[str, float]]]] = None
    text_offset: Optional[List[int]] = None


class ErrorType(str, Enum):
    AUTH_ERROR = "auth_error"
    VALIDATION_ERROR = "validation_error"
    PROVIDER_ERROR = "provider_error"
    RATE_LIMIT = "rate_limit"
    CAPABILITY_UNSUPPORTED = "capability_unsupported"
    INTERNAL_ERROR = "internal_error"


class ErrorResponse(BaseModel):
    error: Dict[str, Any]  # As per spec: type, message, request_id, provider, code