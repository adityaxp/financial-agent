from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Literal


class Settings(BaseSettings):
    APP_NAME: str = "Financial Intelligence Agent"
    APP_VERSION: str = "0.1.0"

    DEBUG: bool = True

    OPENROUTER_API_KEY: str = ""
    OPENAI_API_KEY: str = ""
    OPENROUTER_MODEL: str = "openai/gpt-4.1-mini"
    #OPENAI_MODEL: str = "gpt-4.1-mini"
    OPENAI_MODEL: str = "gpt-4o-mini"
    CHUNKING_STRATEGY: Literal["agentic", "recursive"] = "recursive"
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
    OPENAI_BASE_URL: str = "https://api.openai.com/v1"
    DOCUMENT_PATH: str = "data/apple-2025.pdf"

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore"
    )


settings = Settings()