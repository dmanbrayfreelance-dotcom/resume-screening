from typing import List, Union
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application Settings configured via environment variables or .env file.
    Follows 12-factor configuration principles using pydantic-settings.
    """

    # Project metadata
    PROJECT_NAME: str = "Multimodal Resume Intelligence & Screening Studio"
    API_V1_STR: str = "/api/v1"
    DEBUG: bool = False
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # Cross-Origin Resource Sharing (CORS)
    CORS_ORIGINS: Union[List[str], str] = [
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
        "https://resume-screening-frontend-nine.vercel.app",
        "https://resume-screening-tvrt.onrender.com",
    ]

    # Database Configuration (MongoDB Atlas via .env + Local JSON Fallback)
    MONGODB_URI: str = ""
    MONGODB_DB_NAME: str = "multimodal_resume_intel"
    ENABLE_LOCAL_FALLBACK_STORE: bool = True
    FALLBACK_DATA_DIR: str = "./data/fallback_store"

    # Security & Upload Limits
    ADMIN_API_KEY: str = ""
    MAX_RESUME_SIZE_MB: int = 10
    MAX_VIDEO_SIZE_MB: int = 100

    # Multimodal & NLP Model Configuration
    WHISPER_MODEL_SIZE: str = "base"
    EMBEDDING_BACKEND: str = "bert"
    ALLOW_EMBEDDING_FALLBACK: bool = False
    EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    FASTEMBED_CACHE_DIR: str = "./models_cache/fastembed"
    FASTEMBED_THREADS: int = 1
    MULTIVIEW_CHECKPOINT_PATH: str = "./models/multiview/multiview_best.pt"
    SENTIMENT_MODEL_NAME: str = "nlptown/bert-base-multilingual-uncased-sentiment"

    @property
    def max_resume_size_bytes(self) -> int:
        return self.MAX_RESUME_SIZE_MB * 1024 * 1024

    @property
    def max_video_size_bytes(self) -> int:
        return self.MAX_VIDEO_SIZE_MB * 1024 * 1024

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def assemble_cors_origins(cls, v: Union[str, List[str]]) -> List[str]:
        if isinstance(v, str):
            if v.startswith("[") and v.endswith("]"):
                import json

                try:
                    origins = json.loads(v)
                    return [o.rstrip("/") for o in origins if isinstance(o, str)]
                except Exception:
                    pass
            return [i.strip().rstrip("/") for i in v.split(",") if i.strip()]
        if isinstance(v, list):
            return [o.rstrip("/") if isinstance(o, str) else o for o in v]
        return v

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env", "../../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True,
    )


# Global settings singleton
settings = Settings()
