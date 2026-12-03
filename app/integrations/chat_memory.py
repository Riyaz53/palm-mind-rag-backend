"""
Chat memory in Redis: remembers the conversation of each session.

Why Redis and not PostgreSQL? Chat history is read and written on every single
message, is only needed for a short time, and is fine to lose after a day.
Redis keeps it in memory (very fast) and deletes it by itself after a TTL.

Storage: one Redis list per session, key "chat:<session_id>",
each item is one message saved as JSON: {"role": "user", "content": "..."}.
"""

from collections.abc import Sequence
from typing import Protocol, cast

from redis import Redis
from redis.exceptions import RedisError

from app.core.exceptions import ExternalServiceError
from app.schemas.chat import ChatMessage


class ChatMemory(Protocol):
    def get_history(self, session_id: str) -> list[ChatMessage]: ...

    def add_messages(self, session_id: str, messages: Sequence[ChatMessage]) -> None: ...

    def clear(self, session_id: str) -> None: ...

    def is_healthy(self) -> bool: ...


class RedisChatMemory:
    def __init__(self, redis: Redis, max_messages: int, ttl_seconds: int) -> None:
        self._redis = redis
        self._max_messages = max_messages
        self._ttl_seconds = ttl_seconds

    @staticmethod
    def _key(session_id: str) -> str:
        return f"chat:{session_id}"

    def get_history(self, session_id: str) -> list[ChatMessage]:
        try:
            # The last N messages, oldest first
            raw = cast(list[str], self._redis.lrange(self._key(session_id), -self._max_messages, -1))
        except RedisError as exc:
            raise ExternalServiceError("Chat memory (Redis) is unavailable") from exc
        return [ChatMessage.model_validate_json(item) for item in raw]

    def add_messages(self, session_id: str, messages: Sequence[ChatMessage]) -> None:
        if not messages:
            return
        key = self._key(session_id)
        try:
            # A pipeline sends the three commands together, in one round trip
            pipe = self._redis.pipeline()
            pipe.rpush(key, *[message.model_dump_json() for message in messages])
            pipe.ltrim(key, -self._max_messages, -1)  # keep only the newest N
            pipe.expire(key, self._ttl_seconds)  # each new message restarts the 1-day timer
            pipe.execute()
        except RedisError as exc:
            raise ExternalServiceError("Chat memory (Redis) is unavailable") from exc

    def clear(self, session_id: str) -> None:
        try:
            self._redis.delete(self._key(session_id))
        except RedisError as exc:
            raise ExternalServiceError("Chat memory (Redis) is unavailable") from exc

    def is_healthy(self) -> bool:
        try:
            return bool(self._redis.ping())
        except RedisError:
            return False
