from typing import Dict, Optional
from pydantic import BaseModel


class RequestContext(BaseModel):
    request_id: str
    provider: str
    tenant_id: Optional[str] = None
    headers: Dict[str, str]