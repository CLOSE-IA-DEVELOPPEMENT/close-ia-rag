from functools import lru_cache

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "closeia-rag"
    app_env: str = "development"
    host: str = "0.0.0.0"
    port: int = 8000
    eureka_url: str = "http://localhost:8761/eureka"
    eureka_instance_host: str = "localhost"
    rag_api_key: str = ""
    database_url: str = "sqlite:///./rag.db"
    chunk_size: int = Field(default=900, ge=200)
    chunk_overlap: int = Field(default=120, ge=0)
    embedding_dim: int = Field(default=768, ge=128)
    embedding_provider: str = "local"
    embedding_model: str = "gemini-embedding-2"
    llm_provider: str = "extractive"
    llm_model: str = "gemini-3.8-flash"
    # Délai laissé au modèle choisi par l'administrateur avant de revenir à LLM_MODEL.
    llm_fallback_seconds: float = Field(default=15, gt=0)
    google_api_key: str = ""
    openai_api_key: str = ""

    @model_validator(mode="after")
    def validate_production_security(self):
        if self.app_env == "production" and not self.rag_api_key:
            raise ValueError("RAG_API_KEY doit être défini en production.")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()