"""Admin commands. Usage:  python -m gateway.cli create-tenant --name acme --tpm 100000

Prints the new API key once. Only its SHA-256 hash is stored, so it can't be shown again.
"""

from __future__ import annotations

import argparse
import asyncio

from gateway import db
from gateway.auth import hash_key, new_api_key
from gateway.config import Settings


async def create_tenant(name: str, tpm: int) -> str:
    pool = await db.connect(Settings().database_url)
    try:
        await db.migrate(pool)
        key = new_api_key()
        await pool.execute(
            "INSERT INTO tenants (name, api_key_hash, tpm_limit) VALUES ($1, $2, $3)",
            name,
            hash_key(key),
            tpm,
        )
        return key
    finally:
        await pool.close()


def main() -> None:
    parser = argparse.ArgumentParser(prog="gateway.cli")
    sub = parser.add_subparsers(dest="command", required=True)
    ct = sub.add_parser("create-tenant", help="create a tenant and print its API key")
    ct.add_argument("--name", required=True)
    ct.add_argument("--tpm", type=int, required=True, help="token budget per minute")
    args = parser.parse_args()
    if args.command == "create-tenant":
        print(asyncio.run(create_tenant(args.name, args.tpm)))


if __name__ == "__main__":
    main()
