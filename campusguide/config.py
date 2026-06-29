from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    data_dir: Path = BASE_DIR / "data" / "raw"
    structured_data_dir: Path = BASE_DIR / "data" / "structured"
    chroma_dir: Path = BASE_DIR / "chroma_db"

    embedding_model_name: str = "sentence-transformers/all-mpnet-base-v2"
    retriever_k: int = 5

    llm_provider: str = "local"
    model_name: str = "gpt-4o-mini"
    openai_api_key: str | None = None

    langsmith_tracing: bool = False
    langsmith_project: str = "campusguide-agentic-assistant"


settings = Settings()
