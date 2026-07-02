"""Configuration management using Pydantic settings"""

import os
from typing import Optional
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings"""
    
    # App Configuration
    app_name: str = Field(default="RAG Application", env="APP_NAME")
    app_env: str = Field(default="development", env="APP_ENV")
    debug: bool = Field(default=True, env="DEBUG")
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    
    # OpenAI Configuration
    openai_api_key: Optional[str] = Field(default=None, env="OPENAI_API_KEY")
    
    # LangChain Configuration
    langchain_tracing_v2: bool = Field(default=False, env="LANGCHAIN_TRACING_V2")
    langchain_api_key: Optional[str] = Field(default=None, env="LANGCHAIN_API_KEY")
    langchain_project: Optional[str] = Field(default=None, env="LANGCHAIN_PROJECT")
    
    # Vector Store Configuration
    vector_store_type: str = Field(default="chroma", env="VECTOR_STORE_TYPE")
    chroma_persist_directory: str = Field(
        default="./data/vector_store", 
        env="CHROMA_PERSIST_DIRECTORY"
    )
    
    # Embedding Model Configuration
    embedding_model: str = Field(
        default="text-embedding-3-small",
        env="EMBEDDING_MODEL"
    )
    
    # LLM Configuration
    llm_model: str = Field(default="gpt-3.5-turbo", env="LLM_MODEL")
    llm_temperature: float = Field(default=0.7, env="LLM_TEMPERATURE")
    llm_max_tokens: int = Field(default=1000, env="LLM_MAX_TOKENS")

    # Retrieval Configuration
    # NOTE: Chroma's similarity_search_with_score returns a *distance* (lower = more
    # similar), not a similarity. A fixed distance threshold is fragile because the
    # range depends on the embedding model, and too-strict a value silently discards
    # every relevant chunk. Disabled by default so retrieval "just works"; set a value
    # (max allowed distance) via RETRIEVAL_SCORE_THRESHOLD only if you want filtering.
    retrieval_score_threshold: Optional[float] = Field(
        default=None,
        env="RETRIEVAL_SCORE_THRESHOLD"
    )


    retrieval_search_method: str = Field(
        default="similarity_with_score",
        env="RETRIEVAL_SEARCH_METHOD"
    )

    # MMR Retriever Configuration
    retrieval_mmr_fetch_k: int = Field(default=20, env="RETRIEVAL_MMR_FETCH_K")
    retrieval_mmr_lambda_mult: float = Field(default=0.5, env="RETRIEVAL_MMR_LAMBDA_MULT")

    # YouTube Transcript Proxy (OPTIONAL — only needed to work around YouTube IP bans,
    # which mostly happen on cloud/hosted IPs). Running locally you usually don't need
    # this; leave as None. To enable, paste your Webshare RESIDENTIAL proxy creds here.
    webshare_proxy_username: Optional[str] = None
    webshare_proxy_password: Optional[str] = None
    # Option B: any generic HTTP/HTTPS proxy URL, e.g. http://user:pass@host:port
    youtube_proxy_http: Optional[str] = None
    youtube_proxy_https: Optional[str] = None

    # Document Processing
    document_chunk_size: int = Field(default=1000, env="DOCUMENT_CHUNK_SIZE")
    document_chunk_overlap: int = Field(default=200, env="DOCUMENT_CHUNK_OVERLAP")

    
    # retrieval_search_method: str = Field(
    #     default="similarity",
    #     env="RETRIEVAL_SEARCH_METHOD"
    # )
    
    # Streamlit Configuration
    streamlit_server_port: int = Field(default=8501, env="STREAMLIT_SERVER_PORT")
    streamlit_server_address: str = Field(
        default="0.0.0.0", 
        env="STREAMLIT_SERVER_ADDRESS"
    )
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


# Global settings instance
settings = Settings()
