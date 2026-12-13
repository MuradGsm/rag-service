from pathlib import Path

from pydantic_settings import SettingsConfigDict, BaseSettings

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    llm_api_key: str
    chat_model: str = "nvidia/nemotron-3-ultra-550b-a55b"
    chat_model_url: str = "https://integrate.api.nvidia.com/v1"
    chat_model_provider: str = "openai"
    embed_model_key: str
    embedding_model: str = "nvidia/nemotron-3.5-embed-8b"
    embedding_model_url: str = "https://integrate.api.nvidia.com/v1"
    embbeding_demension: int = 768
    database_url: str
    max_distance: float = 0.7

    model_config = SettingsConfigDict(
        env_file= BASE_DIR / ".env", 
        case_sensitive=False,
        extra="ignore"
    )


settings = Settings()