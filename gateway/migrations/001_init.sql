CREATE TABLE tenants (
    id           BIGSERIAL PRIMARY KEY,
    name         TEXT        NOT NULL UNIQUE,
    api_key_hash CHAR(64)    NOT NULL UNIQUE,
    tpm_limit    INTEGER     NOT NULL CHECK (tpm_limit > 0),
    active       BOOLEAN     NOT NULL DEFAULT TRUE,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE usage_records (
    id                BIGSERIAL PRIMARY KEY,
    tenant_id         BIGINT      NOT NULL REFERENCES tenants (id),
    model             TEXT        NOT NULL,
    prompt_tokens     INTEGER     NOT NULL,
    completion_tokens INTEGER     NOT NULL,
    status            TEXT        NOT NULL,
    latency_ms        INTEGER     NOT NULL,
    ttft_ms           INTEGER,
    created_at        TIMESTAMPTZ NOT NULL
);

-- Billing and dashboards read usage per tenant over a time range.
CREATE INDEX idx_usage_tenant_time ON usage_records (tenant_id, created_at);
