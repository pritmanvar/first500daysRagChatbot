from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openai_api_key: str = ""
    openai_model: str = "gpt-5-nano-2025-08-07"
    embedding_model: str = "text-embedding-3-small"

    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    azure_openai_api_version: str = "2024-02-01"
    azure_openai_deployment_name: str = "gpt-4"
    azure_openai_embedding_deployment: str = "text-embedding-3-small"

    vectorstore_path: str = str(Path(__file__).parent.parent / "vectorstore" / "faiss_index")

    max_history_pairs: int = 10
    retrieval_k: int = 4
    log_level: str = "INFO"

    @property
    def use_azure(self) -> bool:
        return bool(self.azure_openai_endpoint)


settings = Settings()
