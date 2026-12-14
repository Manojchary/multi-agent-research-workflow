"""Environment-backed, validated settings for the research workflow."""
from functools import lru_cache
import os
from pydantic import BaseModel, Field, ValidationError
from dotenv import load_dotenv

load_dotenv()

class Settings(BaseModel):
    model_name: str = "gemini-3.8-flash"
    api_timeout_seconds: float = Field(10.0, gt=0, le=120)
    step_limit: int = Field(6, ge=1, le=20)
    top_k: int = Field(5, ge=1, le=20)
    retry_count: int = Field(2, ge=0, le=8)
    bus_type: str = "memory"
    google_api_key: str | None = None
    gcp_project: str | None = None
    corpus_path: str = "data/corpus.jsonl"
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> "Settings":
        raw = {"model_name": os.getenv("MODEL_NAME", "gemini-3.8-flash"),
               "api_timeout_seconds": os.getenv("API_TIMEOUT_SECONDS", "10"),
               "step_limit": os.getenv("STEP_LIMIT", "6"),
               "top_k": os.getenv("TOP_K", "5"), "retry_count": os.getenv("RETRY_COUNT", "2"),
               "bus_type": os.getenv("BUS_TYPE", "memory"), "google_api_key": os.getenv("GOOGLE_API_KEY"),
               "gcp_project": os.getenv("GCP_PROJECT"), "corpus_path": os.getenv("CORPUS_PATH", "data/corpus.jsonl"),
               "log_level": os.getenv("LOG_LEVEL", "INFO")}
        settings = cls.model_validate(raw)
        if settings.bus_type not in {"memory", "pubsub"}:
            raise ValueError("BUS_TYPE must be 'memory' or 'pubsub'")
        if settings.log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("LOG_LEVEL must be a standard logging level")
        return settings

try:
    settings = Settings.from_env()
except (ValidationError, ValueError) as exc:
    raise RuntimeError(f"Invalid environment configuration: {exc}") from exc
