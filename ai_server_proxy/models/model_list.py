from typing import Any, Dict, List, Optional, Literal
from pydantic import BaseModel, ConfigDict


class Model(BaseModel):
    model_config = ConfigDict(extra='allow')

    id: str
    object: Literal["model"]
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

    object: Literal["list"]
    data: List[Model]