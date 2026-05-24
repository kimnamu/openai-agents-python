"""Unit tests for ValkeySession.

These tests mock the GlideClient interface so they run without a real Valkey server.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from agents import TResponseInputItem

# Skip if valkey-glide is not installed; we mock it for unit tests anyway.
pytestmark = [pytest.mark.asyncio]


class FakeGlideClient:
    """In-memory fake of the GLIDE client for testing."""

    def __init__(self):
        self._data: dict[str, Any] = {}
        self._lists: dict[str, list[str]] = {}
        self._hashes: dict[str, dict[str, str]] = {}

    async def lrange(self, key: str, start: int, end: int) -> list[bytes]:
        lst = self._lists.get(key, [])
        if end == -1:
            end = len(lst)
        else:
            end = end + 1
        if start < 0:
            start = max(0, len(lst) + start)
        return [item.encode() for item in lst[start:end]]

    async def rpush(self, key: str, items: list[str]) -> int:
        if key not in self._lists:
            self._lists[key] = []
        self._lists[key].extend(items)
        return len(self._lists[key])

    async def rpop(self, key: str) -> bytes | None:
        lst = self._lists.get(key, [])
        if not lst:
            return None
        return lst.pop().encode()

    async def delete(self, keys: list[str]) -> int:
        count = 0
        for key in keys:
            if key in self._lists:
                del self._lists[key]
                count += 1
            if key in self._hashes:
                del self._hashes[key]
                count += 1
        return count

    async def hset(self, key: str, field_values: dict[str, str]) -> int:
        if key not in self._hashes:
            self._hashes[key] = {}
        self._hashes[key].update(field_values)
        return len(field_values)

    async def hsetnx(self, key: str, field: str, value: str) -> bool:
        if key not in self._hashes:
            self._hashes[key] = {}
        if field not in self._hashes[key]:
            self._hashes[key][field] = value
            return True
        return False

    async def expire(self, key: str, seconds: int) -> bool:
        return True

    async def ping(self) -> str:
        return "PONG"

    async def close(self) -> None:
        pass


@pytest.fixture
def fake_client() -> FakeGlideClient:
    return FakeGlideClient()


def _create_session(fake_client: FakeGlideClient, session_id: str = "test-session", **kwargs):
    """Create a ValkeySession with the mock client."""
    # Patch the import so ValkeySession can be loaded without valkey-glide installed.
    with patch.dict(
        "sys.modules",
        {
            "glide": type(
                "glide",
                (),
                {
                    "GlideClient": type(fake_client),
                    "GlideClientConfiguration": None,
                    "NodeAddress": None,
                },
            )
        },
    ):
        from agents.extensions.memory.valkey_session import ValkeySession

        return ValkeySession(
            session_id=session_id,
            valkey_client=fake_client,  # type: ignore[arg-type]
            **kwargs,
        )


async def test_add_and_get_items(fake_client):
    session = _create_session(fake_client)

    items: list[TResponseInputItem] = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
    ]
    await session.add_items(items)

    retrieved = await session.get_items()
    assert len(retrieved) == 2
    assert retrieved[0]["content"] == "Hello"
    assert retrieved[1]["content"] == "Hi there!"


async def test_get_items_with_limit(fake_client):
    session = _create_session(fake_client)

    items: list[TResponseInputItem] = [
        {"role": "user", "content": "1"},
        {"role": "user", "content": "2"},
        {"role": "user", "content": "3"},
        {"role": "user", "content": "4"},
        {"role": "user", "content": "5"},
    ]
    await session.add_items(items)

    retrieved = await session.get_items(limit=3)
    assert len(retrieved) == 3
    assert retrieved[0]["content"] == "3"
    assert retrieved[2]["content"] == "5"


async def test_get_items_limit_zero(fake_client):
    session = _create_session(fake_client)
    await session.add_items([{"role": "user", "content": "hello"}])

    retrieved = await session.get_items(limit=0)
    assert retrieved == []


async def test_pop_item(fake_client):
    session = _create_session(fake_client)

    items: list[TResponseInputItem] = [
        {"role": "user", "content": "First"},
        {"role": "assistant", "content": "Second"},
    ]
    await session.add_items(items)

    popped = await session.pop_item()
    assert popped is not None
    assert popped["content"] == "Second"

    remaining = await session.get_items()
    assert len(remaining) == 1
    assert remaining[0]["content"] == "First"


async def test_pop_item_empty(fake_client):
    session = _create_session(fake_client)
    popped = await session.pop_item()
    assert popped is None


async def test_clear_session(fake_client):
    session = _create_session(fake_client)

    await session.add_items([{"role": "user", "content": "Hello"}])
    assert len(await session.get_items()) == 1

    await session.clear_session()
    assert len(await session.get_items()) == 0


async def test_add_empty_items(fake_client):
    session = _create_session(fake_client)
    await session.add_items([])
    assert len(await session.get_items()) == 0


async def test_session_isolation(fake_client):
    session1 = _create_session(fake_client, session_id="session-1")
    session2 = _create_session(fake_client, session_id="session-2")

    await session1.add_items([{"role": "user", "content": "From session 1"}])
    await session2.add_items([{"role": "user", "content": "From session 2"}])

    items1 = await session1.get_items()
    items2 = await session2.get_items()

    assert len(items1) == 1
    assert items1[0]["content"] == "From session 1"
    assert len(items2) == 1
    assert items2[0]["content"] == "From session 2"


async def test_ping(fake_client):
    session = _create_session(fake_client)
    assert await session.ping() is True


async def test_ttl_is_applied(fake_client):
    session = _create_session(fake_client, ttl=3600)

    await session.add_items([{"role": "user", "content": "hello"}])
    # TTL is set via expire calls; since our fake always returns True,
    # we just verify it doesn't raise.
    assert len(await session.get_items()) == 1


async def test_close_owned_client():
    """Verify close() calls client.close() when the session owns the client."""
    mock_client = AsyncMock()
    mock_client.ping = AsyncMock(return_value="PONG")

    with patch.dict(
        "sys.modules",
        {
            "glide": type(
                "glide",
                (),
                {
                    "GlideClient": type(mock_client),
                    "GlideClientConfiguration": None,
                    "NodeAddress": None,
                },
            )
        },
    ):
        from agents.extensions.memory.valkey_session import ValkeySession

        session = ValkeySession(
            session_id="owned-test",
            valkey_client=mock_client,
        )
        session._owns_client = True
        await session.close()
        mock_client.close.assert_called_once()


async def test_close_external_client():
    """Verify close() does NOT close externally-injected clients."""
    mock_client = AsyncMock()

    with patch.dict(
        "sys.modules",
        {
            "glide": type(
                "glide",
                (),
                {
                    "GlideClient": type(mock_client),
                    "GlideClientConfiguration": None,
                    "NodeAddress": None,
                },
            )
        },
    ):
        from agents.extensions.memory.valkey_session import ValkeySession

        session = ValkeySession(
            session_id="external-test",
            valkey_client=mock_client,
        )
        # _owns_client defaults to False
        await session.close()
        mock_client.close.assert_not_called()
