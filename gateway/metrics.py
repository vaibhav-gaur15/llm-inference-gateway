from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram


class Metrics:
    """One registry per app instance, so tests can build many apps without duplicate-metric errors."""

    def __init__(self) -> None:
        r = self.registry = CollectorRegistry()
        self.requests = Counter(
            "gateway_requests_total", "Chat requests by outcome", ["model", "status"], registry=r
        )
        self.ttft = Histogram(
            "gateway_ttft_seconds",
            "Time from request arrival to the first content token",
            ["model"],
            buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5),
            registry=r,
        )
        self.latency = Histogram(
            "gateway_request_seconds",
            "Time from request arrival to the end of the response",
            ["model"],
            buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30),
            registry=r,
        )
        self.queue_wait = Histogram(
            "gateway_queue_wait_seconds",
            "Time spent waiting for a replica with free capacity",
            ["model"],
            buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2),
            registry=r,
        )
        self.tokens = Counter("gateway_tokens_total", "Tokens processed", ["model", "kind"], registry=r)
        self.retries = Counter(
            "gateway_upstream_retries_total", "Requests retried on another replica", ["model"], registry=r
        )
        self.replica_inflight = Gauge(
            "gateway_replica_inflight", "In-flight requests per replica", ["model", "replica"], registry=r
        )
        self.replica_breaker_open = Gauge(
            "gateway_replica_breaker_open",
            "1 when the replica's circuit is open or half-open",
            ["model", "replica"],
            registry=r,
        )
        self.budget_rejected = Counter(
            "gateway_budget_rejected_total", "Requests rejected by the token budget", ["tenant"], registry=r
        )
        self.budget_fail_open = Counter(
            "gateway_budget_fail_open_total", "Requests allowed because Redis was unavailable", registry=r
        )
        self.usage_dropped = Counter(
            "gateway_usage_dropped_total", "Usage records dropped (queue full or flush failed)", registry=r
        )
