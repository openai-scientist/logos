"""SePay's sandbox: its bank accounts, and a transfer into one of them that moves no money.

SePay reports that transfer to the webhook as it reports a real one. The address is fixed: nothing
here can reach the live API."""

from dataclasses import dataclass
from typing import Any
from uuid import UUID

import httpx

SANDBOX = "https://userapi-sandbox.sepay.vn/v2"


class SandboxError(Exception):
    """SePay could not be reached or refused."""


@dataclass(frozen=True)
class SandboxAccount:
    id: str
    bank: str
    number: str
    holder: str | None


class Sandbox:
    def __init__(self, token: str, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._options: dict[str, Any] = {
            "headers": {"Authorization": f"Bearer {token}", "Accept": "application/json"},
            "timeout": 15,
            "transport": transport,
        }

    async def accounts(self) -> list[SandboxAccount]:
        """The accounts in use, as SePay names them."""
        rows = await self._call("GET", "/bank-accounts", params={"per_page": 100, "active": "1"})
        try:
            return [
                SandboxAccount(
                    id=str(row["id"]),
                    bank=row["bank_short_name"],
                    number=row["account_number"],
                    holder=row.get("account_holder_name") or None,
                )
                for row in rows
            ]
        except (KeyError, TypeError) as exc:
            raise SandboxError("SePay's list of bank accounts could not be read") from exc

    async def transfer(self, number: str, amount: int, content: str, *, key: UUID) -> None:
        """The same key again is the same transfer, however often it is sent."""
        account = next((a for a in await self.accounts() if a.number == number), None)
        if account is None:
            raise SandboxError("SePay's sandbox no longer has this bank account")
        await self._call(
            "POST",
            "/transactions/simulate",
            json={
                "type": "payment_in",
                "amount": amount,
                "bank_account_xid": account.id,
                "overrides": {"content": content},
            },
            headers={"X-Idempotency-Key": str(key)},
        )

    async def _call(self, method: str, path: str, **request: Any) -> Any:
        try:
            async with httpx.AsyncClient(**self._options) as client:
                response = await client.request(method, SANDBOX + path, **request)
        except httpx.HTTPError as exc:
            raise SandboxError("SePay's sandbox could not be reached") from exc
        if response.status_code == 401:
            raise SandboxError("SePay did not accept the sandbox API token")
        if not response.is_success:
            raise SandboxError(f"SePay's sandbox refused the request ({response.status_code})")
        try:
            return response.json()["data"]
        except (ValueError, KeyError, TypeError) as exc:
            raise SandboxError("SePay's sandbox gave an answer that could not be read") from exc
