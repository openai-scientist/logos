import pytest

from management.connections.connectors.base import ConnectorError
from management.connections.connectors.network_guard import (
    resolve_public_host,
)

PUBLIC = "93.184.216.34"


def resolver_for(table: dict[str, list[str]]):
    asked: list[str] = []

    async def resolve(host: str, port: int) -> list[str]:
        asked.append(host)
        if host not in table:
            raise OSError("name not known")
        return table[host]

    resolve.asked = asked
    return resolve


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",
        "10.0.0.5",
        "172.16.0.1",
        "192.168.1.1",
        "169.254.169.254",
        "100.64.0.1",
        "0.0.0.0",
        "255.255.255.255",
        "224.0.0.1",
        "ff02::1",
        "::1",
        "fe80::1",
        "fd00::1",
        "::ffff:10.0.0.1",
        "::ffff:127.0.0.1",
        # IPv6 prefixes that embed an IPv4 destination.
        "64:ff9b::a00:1",
        "64:ff9b:1::a00:1",
        "2002:a00:1::",
        "2001:0:a00:1::",
        "::10.0.0.1",
    ],
)
async def test_internal_addresses_are_refused(address: str) -> None:
    resolver = resolver_for({"db.example.com": [address]})
    for host in (address, "db.example.com"):
        with pytest.raises(ConnectorError) as raised:
            await resolve_public_host(host, 5432, resolver=resolver)
        assert raised.value.reason == "host_not_allowed"


@pytest.mark.asyncio
async def test_one_internal_address_among_several_refuses_the_host() -> None:
    resolver = resolver_for({"mixed.example.com": [PUBLIC, "10.0.0.5"]})

    with pytest.raises(ConnectorError) as raised:
        await resolve_public_host("mixed.example.com", 5432, resolver=resolver)

    assert raised.value.reason == "host_not_allowed"
