from typing import List, Optional
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    proxy_api_key: str

    # Optional CORS allowlist
    cors_origins: List[str] = []

    # Optional limits
    max_max_tokens: Optional[int] = None

    class Config:
        env_prefix = ""  # No prefix, use PROXY_API_KEY directly


def get_settings():
    return Settings()