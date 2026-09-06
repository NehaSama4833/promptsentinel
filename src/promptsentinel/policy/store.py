"""DynamoDB-backed policy store.

Falls back to Settings-derived defaults if no policy has been explicitly
saved yet for a given policy_id, so the service works out of the box
without requiring a policy to be configured first. Numbers are stored as
Decimal (DynamoDB has no native float type) and converted back to float
on read.
"""

from __future__ import annotations

from decimal import Decimal

import boto3

from promptsentinel.config import settings
from promptsentinel.policy.models import Policy


class PolicyStore:
    def __init__(self, table_name: str, endpoint_url: str | None = None, region: str = "us-east-1"):
        self._table_name = table_name
        self._resource = boto3.resource("dynamodb", region_name=region, endpoint_url=endpoint_url)
        self._table = self._resource.Table(table_name)

    def ensure_table(self) -> None:
        """Creates the policy table if it doesn't already exist. Safe to
        call repeatedly - needed for local dev/tests where the table
        doesn't pre-exist (LocalStack, moto, or a fresh DynamoDB)."""
        existing_tables = [t.name for t in self._resource.tables.all()]
        if self._table_name in existing_tables:
            return

        table = self._resource.create_table(
            TableName=self._table_name,
            KeySchema=[{"AttributeName": "policy_id", "KeyType": "HASH"}],
            AttributeDefinitions=[{"AttributeName": "policy_id", "AttributeType": "S"}],
            BillingMode="PAY_PER_REQUEST",
        )
        table.wait_until_exists()

    def get_policy(self, policy_id: str = "default") -> Policy:
        response = self._table.get_item(Key={"policy_id": policy_id})
        item = response.get("Item")
        if item is None:
            return Policy(
                policy_id=policy_id,
                redact_threshold=settings.redact_threshold,
                block_threshold=settings.block_threshold,
            )
        return Policy(
            policy_id=item["policy_id"],
            redact_threshold=float(item["redact_threshold"]),
            block_threshold=float(item["block_threshold"]),
        )

    def save_policy(self, policy: Policy) -> None:
        self._table.put_item(
            Item={
                "policy_id": policy.policy_id,
                "redact_threshold": Decimal(str(policy.redact_threshold)),
                "block_threshold": Decimal(str(policy.block_threshold)),
            }
        )
