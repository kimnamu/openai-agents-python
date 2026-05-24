"""Valkey-powered Session backend using the Valkey-GLIDE client.

Usage::

    from agents.extensions.memory import ValkeySession

    # Create from Valkey URL
    session = ValkeySession.from_url(
        session_id="user-123",
        url="valkey://localhost:6379/0",
    )

    # Or pass an existing GlideClient that your application already manages
    session = ValkeySession(
        session_id="user-123",
        valkey_client=my_glide_client,
    )

    await Runner.run(agent, "Hello", session=session)
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from ._optional_imports import raise_optional_dependency_error

try:
    from glide import GlideClient, GlideClientConfiguration, NodeAddress
except ImportError as e:
    raise_optional_dependency_error(
        "ValkeySession",
        dependency_name="valkey-glide",
        extra_name="valkey",
        cause=e,
    )

from ...items import TResponseInputItem
from ...memory.session import SessionABC
from ...memory.session_settings import SessionSettings, resolve_session_limit


def _parse_url(url: str) -> tuple[str, int, bool]:
    """Parse a valkey:// or rediss:// URL into (host, port, use_tls)."""
    use_tls = url.startswith("valkeys://") or url.startswith("rediss://")
    cleaned = url.split("://", 1)[-1]
    # Strip path (e.g., /0) — GLIDE does not use DB selection via URL.
    host_port = cleaned.split("/", 1)[0]
    if ":" in host_port:
        host, port_str = host_port.rsplit(":", 1)
        port = int(port_str)
    else:
        host = host_port
        port = 6379
    return host, port, use_tls


class ValkeySession(SessionABC):
    """Valkey implementation of [`Session`][agents.memory.session.Session].

    Uses the `valkey-glide` client library, which is optimized for Valkey
    and maintained by the Valkey project.
    """

    session_settings: SessionSettings | None = None

    def __init__(
        self,
        session_id: str,
        *,
        valkey_client: GlideClient,
        key_prefix: str = "agents:session",
        ttl: int | None = None,
        session_settings: SessionSettings | None = None,
    ):
        """Initializes a new ValkeySession.

        Args:
            session_id (str): Unique identifier for the conversation.
            valkey_client (GlideClient): A pre-configured Valkey GLIDE client.
            key_prefix (str, optional): Prefix for keys to avoid collisions.
                Defaults to "agents:session".
            ttl (int | None, optional): Time-to-live in seconds for session data.
                If None, data persists indefinitely. Defaults to None.
            session_settings (SessionSettings | None): Session configuration settings including
                default limit for retrieving items. If None, uses default SessionSettings().
        """
        self.session_id = session_id
        self.session_settings = session_settings or SessionSettings()
        self._client = valkey_client
        self._key_prefix = key_prefix
        self._ttl = ttl
        self._lock = asyncio.Lock()
        self._owns_client = False

        # Key patterns
        self._session_key = f"{self._key_prefix}:{self.session_id}"
        self._messages_key = f"{self._session_key}:messages"
        self._counter_key = f"{self._session_key}:counter"

    @classmethod
    async def from_url(
        cls,
        session_id: str,
        *,
        url: str,
        client_kwargs: dict[str, Any] | None = None,
        session_settings: SessionSettings | None = None,
        **kwargs: Any,
    ) -> ValkeySession:
        """Create a session from a Valkey URL string.

        Supports valkey://, valkeys://, redis://, and rediss:// schemes.

        Args:
            session_id (str): Conversation ID.
            url (str): Valkey URL, e.g. "valkey://localhost:6379/0".
            client_kwargs (dict[str, Any] | None): Additional keyword arguments forwarded to
                GlideClientConfiguration.
            session_settings (SessionSettings | None): Session configuration settings including
                default limit for retrieving items. If None, uses default SessionSettings().
            **kwargs: Additional keyword arguments forwarded to the main constructor
                (e.g., key_prefix, ttl, etc.).

        Returns:
            ValkeySession: An instance connected to the specified Valkey server.
        """
        host, port, use_tls = _parse_url(url)
        client_kwargs = client_kwargs or {}

        config = GlideClientConfiguration(
            addresses=[NodeAddress(host=host, port=port)],
            use_tls=use_tls,
            **client_kwargs,
        )
        client = await GlideClient.create(config)

        session = cls(
            session_id,
            valkey_client=client,
            session_settings=session_settings,
            **kwargs,
        )
        session._owns_client = True
        return session

    async def _serialize_item(self, item: TResponseInputItem) -> str:
        """Serialize an item to JSON string. Can be overridden by subclasses."""
        return json.dumps(item, separators=(",", ":"))

    async def _deserialize_item(self, item: str) -> TResponseInputItem:
        """Deserialize a JSON string to an item. Can be overridden by subclasses."""
        return json.loads(item)  # type: ignore[no-any-return]

    async def _set_ttl_if_configured(self, *keys: str) -> None:
        """Set TTL on keys if configured."""
        if self._ttl is not None:
            for key in keys:
                await self._client.expire(key, self._ttl)

    # ------------------------------------------------------------------
    # Session protocol implementation
    # ------------------------------------------------------------------

    async def get_items(self, limit: int | None = None) -> list[TResponseInputItem]:
        """Retrieve the conversation history for this session.

        Args:
            limit: Maximum number of items to retrieve. If None, uses session_settings.limit.
                   When specified, returns the latest N items in chronological order.

        Returns:
            List of input items representing the conversation history.
        """
        session_limit = resolve_session_limit(limit, self.session_settings)

        async with self._lock:
            if session_limit is None:
                raw_messages = await self._client.lrange(self._messages_key, 0, -1)
            else:
                if session_limit <= 0:
                    return []
                raw_messages = await self._client.lrange(self._messages_key, -session_limit, -1)

            items: list[TResponseInputItem] = []
            for raw_msg in raw_messages:
                try:
                    if isinstance(raw_msg, bytes):
                        msg_str = raw_msg.decode("utf-8")
                    else:
                        msg_str = raw_msg
                    item = await self._deserialize_item(msg_str)
                    items.append(item)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue

            return items

    async def add_items(self, items: list[TResponseInputItem]) -> None:
        """Add new items to the conversation history.

        Args:
            items: List of input items to add to the history.
        """
        if not items:
            return

        async with self._lock:
            now = str(int(time.time()))

            # Set session metadata.
            await self._client.hset(self._session_key, {"session_id": self.session_id})
            await self._client.hsetnx(self._session_key, "created_at", now)

            # Serialize and push all items.
            serialized_items: list[str] = []
            for item in items:
                serialized = await self._serialize_item(item)
                serialized_items.append(serialized)

            if serialized_items:
                await self._client.rpush(self._messages_key, serialized_items)

            # Update the session timestamp.
            await self._client.hset(self._session_key, {"updated_at": now})

            # Set TTL if configured.
            await self._set_ttl_if_configured(
                self._session_key, self._messages_key, self._counter_key
            )

    async def pop_item(self) -> TResponseInputItem | None:
        """Remove and return the most recent item from the session.

        Returns:
            The most recent item if it exists, None if the session is empty.
        """
        async with self._lock:
            while True:
                raw_msg = await self._client.rpop(self._messages_key)

                if raw_msg is None:
                    return None

                try:
                    if isinstance(raw_msg, bytes):
                        msg_str = raw_msg.decode("utf-8")
                    else:
                        msg_str = raw_msg
                    return await self._deserialize_item(msg_str)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue

    async def clear_session(self) -> None:
        """Clear all items for this session."""
        async with self._lock:
            await self._client.delete([self._session_key, self._messages_key, self._counter_key])

    async def close(self) -> None:
        """Close the Valkey connection.

        Only closes the connection if this session owns the client
        (i.e., created via from_url). If the client was injected externally,
        the caller is responsible for managing its lifecycle.
        """
        if self._owns_client:
            await self._client.close()

    async def ping(self) -> bool:
        """Test Valkey connectivity.

        Returns:
            True if Valkey is reachable, False otherwise.
        """
        try:
            await self._client.ping()
            return True
        except Exception:
            return False
