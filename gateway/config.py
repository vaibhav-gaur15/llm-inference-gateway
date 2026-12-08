from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration comes from GW_* environment variables. Complex values (replicas) are JSON."""

    model_config = SettingsConfigDict(env_prefix="GW_")

    database_url: str = "postgresql://gateway:gateway@localhost:5432/gateway"
    redis_url: str = "redis://localhost:6379/0"

    # model name -> replica base URLs, e.g. GW_REPLICAS='{"demo-8b": ["http://replica-a:9000"]}'
    replicas: dict[str, list[str]] = {"demo-8b": ["http://localhost:9001"]}

    # Routing and admission control
    replica_max_inflight: int = 32  # per replica, per gateway process
    queue_timeout_s: float = 2.0  # how long a request may wait for a free replica before 503
    max_attempts: int = 2  # total tries across replicas, only before the first token is sent
    breaker_failure_threshold: int = 5  # consecutive failures that open a replica's circuit
    breaker_cooldown_s: float = 10.0  # how long an open circuit stays open before one probe request

    # Upstream HTTP
    upstream_connect_timeout_s: float = 1.0
    upstream_read_timeout_s: float = 30.0  # max gap between streamed chunks

    # Requests
    default_max_tokens: int = 256

    # Usage metering
    usage_flush_interval_s: float = 1.0
    usage_queue_max: int = 10_000

    # Tenant cache: how long a key lookup is trusted (also how long a revoked key keeps working)
    tenant_cache_ttl_s: float = 30.0
