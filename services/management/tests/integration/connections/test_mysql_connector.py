import asyncio
import struct
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor

import pymysql
import pytest
from pymysql.constants import CLIENT
from pymysql.cursors import SSCursor

from management.connections.connectors import mysql
from management.connections.connectors.base import REASON_MESSAGES, ConnectorError, QuerySource
from management.connections.connectors.mysql import MysqlConnector
from management.connections.connectors.network_guard import ResolvedHost
from management.connections.connectors.values import to_text
from tests.helpers.connections import tcp_server

PASSWORD = "s3cret-value"
OK_PACKET = b"\x00\x00\x00\x02\x00\x00\x00"
# What a server has to offer for the driver to sign in with a scrambled password.
CAPABILITIES = (
    CLIENT.LONG_PASSWORD
    | CLIENT.CONNECT_WITH_DB
    | CLIENT.PROTOCOL_41
    | CLIENT.TRANSACTIONS
    | CLIENT.SECURE_CONNECTION
    | CLIENT.PLUGIN_AUTH
)


@pytest.fixture
def pool() -> Iterator[ThreadPoolExecutor]:
    # One thread: a call that left its thread behind would make the next one wait.
    executor = ThreadPoolExecutor(max_workers=1)
    yield executor
    executor.shutdown(wait=False, cancel_futures=True)


def connector(
    pool: ThreadPoolExecutor,
    port: int,
    *,
    hostname: str = "db.example.test",
    ssl_mode: str = "disable",
    deadline: float = 5,
) -> MysqlConnector:
    return MysqlConnector(
        ResolvedHost(hostname=hostname, ip="127.0.0.1", port=port),
        {"username": "reader", "database": "analytics", "ssl": ssl_mode},
        {"password": PASSWORD},
        executor=pool,
        connect_timeout=deadline,
        query_timeout=deadline,
        stream_timeout=deadline,
    )


def packet(sequence: int, payload: bytes) -> bytes:
    return len(payload).to_bytes(3, "little") + bytes([sequence]) + payload


def greeting(capabilities: int) -> bytes:
    return packet(
        0,
        b"\x0a8.0.0-fake\x00"
        + struct.pack("<I", 7)
        + b"saltsalt\x00"
        + struct.pack("<HBHHB", capabilities & 0xFFFF, 45, 2, capabilities >> 16, 21)
        + bytes(10)
        + b"saltsaltsalt\x00mysql_native_password\x00",
    )


async def read_packet(reader: asyncio.StreamReader) -> bytes | None:
    """The payload of the next packet, or None once the client has gone."""
    try:
        header = await reader.readexactly(4)
        return await reader.readexactly(int.from_bytes(header[:3], "little"))
    except (asyncio.IncompleteReadError, ConnectionError):
        return None


class FakeServer:
    """Speaks enough of the protocol to sign any user in and to answer statements.

    `answer` gives the reply to a statement: a payload, the payloads of several packets, or
    None to stop answering for good.
    """

    def __init__(
        self,
        *,
        capabilities: int = CAPABILITIES,
        answer: Callable[[bytes], bytes | list[bytes] | None] = lambda statement: OK_PACKET,
        delay: float = 0,
    ) -> None:
        self._capabilities = capabilities
        self._answer = answer
        # How long the server waits before each thing it sends.
        self._delay = delay
        # The first packet of each client after the greeting; None when it sent nothing.
        self.sign_ins: list[bytes | None] = []
        self.statements: list[bytes] = []
        # Every packet a signed-in client sent, statement or not.
        self.received: list[bytes] = []
        self.release = asyncio.Event()
        # Set when a statement has been left without an answer.
        self.stalled = asyncio.Event()
        # Set when a client that was signed in has closed its connection.
        self.left = asyncio.Event()

    async def __call__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await asyncio.sleep(self._delay)
        writer.write(greeting(self._capabilities))
        await writer.drain()
        first = await read_packet(reader)
        self.sign_ins.append(first)
        if first is None:
            return
        await asyncio.sleep(self._delay)
        writer.write(packet(2, OK_PACKET))
        while (command := await read_packet(reader)) is not None:
            self.received.append(command)
            if command[:1] != b"\x03":
                break
            self.statements.append(command[1:])
            reply = self._answer(command[1:])
            if reply is None:
                self.stalled.set()
                waiting = asyncio.create_task(self.release.wait())
                gone = asyncio.create_task(reader.read(1))
                await asyncio.wait([waiting, gone], return_when=asyncio.FIRST_COMPLETED)
                waiting.cancel()
                gone.cancel()
                break
            await asyncio.sleep(self._delay)
            payloads = [reply] if isinstance(reply, bytes) else reply
            for sequence, payload in enumerate(payloads, start=1):
                writer.write(packet(sequence, payload))
            await writer.drain()
        self.left.set()
        writer.close()


async def reason_of(target: MysqlConnector) -> str:
    with pytest.raises(ConnectorError) as raised:
        await target.test()
    # Nothing the driver said, and no credential, reaches the caller.
    assert PASSWORD not in raised.value.message
    assert raised.value.__cause__ is None
    return raised.value.reason


async def read(target: MysqlConnector, source, *, max_rows: int | None):
    async with target.open_rows(source, max_rows=max_rows) as stream:
        rows = [[to_text(value) for value in row] async for row in stream.rows]
        return [(column.name, column.type) for column in stream.columns], rows


async def reason_and_message(target: MysqlConnector, source) -> tuple[str, str]:
    with pytest.raises(ConnectorError) as raised:
        await read(target, source, max_rows=10)
    return raised.value.reason, raised.value.message


def query(sql: str) -> QuerySource:
    return QuerySource(type="query", sql=sql)


def test_what_the_server_says_about_the_statements_sent_ahead_is_not_passed_on(run, pool) -> None:
    async def scenario() -> None:
        refusal = b"\xff" + struct.pack("<H", 1064) + b"#42000" + b"no transactions here"
        server = FakeServer(answer=lambda sql: refusal if sql.startswith(b"START") else OK_PACKET)
        async with tcp_server(server) as port:
            assert await reason_and_message(connector(pool, port), query("SELECT 1")) == (
                "query_failed",
                REASON_MESSAGES["query_failed"],
            )
            # The user's statement is not sent to a session that could not be made read-only.
            assert b"SELECT 1" not in server.statements

    run(scenario())


def test_require_never_falls_back_to_an_unencrypted_connection(run, pool) -> None:
    async def scenario() -> None:
        server = FakeServer()
        async with tcp_server(server) as port:
            assert await reason_of(connector(pool, port, ssl_mode="require")) == "tls_unavailable"
            assert await reason_of(connector(pool, port, ssl_mode="verify-full")) == (
                "tls_unavailable"
            )
            await asyncio.sleep(0.05)
            # The client left without sending its user name or anything else.
            assert server.sign_ins == [None, None]

    run(scenario())


def test_a_server_that_asks_for_a_local_file_is_not_given_it(run, pool) -> None:
    async def scenario() -> None:
        def asks_for_a_file(statement: bytes) -> bytes:
            # The reply a server gives to LOAD DATA LOCAL INFILE, sent here to a plain SELECT.
            return b"\xfb/etc/hosts" if statement == b"SELECT secrets" else OK_PACKET

        server = FakeServer(answer=asks_for_a_file)
        async with tcp_server(server) as port:
            target = connector(pool, port)
            assert await reason_and_message(target, query("SELECT secrets")) == (
                "query_failed",
                REASON_MESSAGES["query_failed"],
            )
            await asyncio.wait_for(server.left.wait(), 2)
            # The request for the file is the last thing the client answered to: it sent
            # nothing after the statement, not even a goodbye.
            assert server.received[-1] == b"\x03SELECT secrets"

    run(scenario())


def test_the_driver_is_never_allowed_local_files_or_several_statements(pool, monkeypatch) -> None:
    made = []
    real_connect = pymysql.connect

    def recording(**options):
        made.append((options, real_connect(**options)))
        return made[-1][1]

    monkeypatch.setattr(mysql.pymysql, "connect", recording)
    with pytest.raises(ConnectorError):
        asyncio.run(connector(pool, 1, ssl_mode="require", deadline=1).test())

    ((options, connection),) = made
    assert options["local_infile"] is False
    assert "client_flag" not in options
    assert connection.client_flag & (CLIENT.LOCAL_FILES | CLIENT.MULTI_STATEMENTS) == 0
    # The address the network guard checked, never the name; and no settings file of this
    # server's own.
    assert options["host"] == "127.0.0.1"
    assert not {"read_default_file", "read_default_group", "unix_socket"} & set(options)
    assert options["cursorclass"] is SSCursor
