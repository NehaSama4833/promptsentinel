"""Central configuration for PromptSentinel.

All values are overridable via environment variables (see .env.example).
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="PS_", extra="ignore")

    # --- Service ---
    app_name: str = "PromptSentinel"
    environment: str = "local"

    # --- Detection ---
    classifier_model_id: str = "protectai/deberta-v3-base-prompt-injection-v2"
    embedding_model_id: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Score thresholds (0.0-1.0). Above block_threshold -> block.
    # Between redact_threshold and block_threshold -> redact.
    # Below redact_threshold -> allow.
    redact_threshold: float = 0.5
    block_threshold: float = 0.85

    # --- Canary tokens ---
    canary_token_prefix: str = "sentinel-canary"

    # --- Backends ---
    llm_backend: str = "bedrock"  # or "openai_compatible"
    bedrock_region: str = "us-east-1"
    bedrock_model_id: str = "anthropic.claude-3-haiku-20240307-v1:0"

    # --- Infra (local dev defaults point at docker-compose services) ---
    opensearch_host: str = "http://localhost:9200"
    dynamodb_endpoint_url: str = "http://localhost:4566"  # LocalStack
    aws_region: str = "us-east-1"
    policy_table_name: str = "promptsentinel-policy"
    audit_table_name: str = "promptsentinel-audit"


settings = Settings()
