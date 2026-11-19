"""Real-time event streaming and pub/sub architecture for TORQ CODE.

Maintains per-run and session-level event queues for Server-Sent Events (SSE).
Buffers event histories for seamless client reconnection and replay.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import logging
import uuid
from typing import Any, AsyncGenerator, Optional
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class RunEvent(BaseModel):
    """Standardized event envelope for real-time SSE streaming."""

    event_id: str = Field(default_factory=lambda: f"evt-{uuid.uuid4().hex[:8]}")
    run_id: str
    session_id: str = "session-1"
    sequence: int = 0
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    event_type: str
    payload: dict[str, Any] = Field(default_factory=dict)

    def to_sse(self) -> str:
        """Format as standard Server-Sent Event text."""
        data_str = json.dumps(self.model_dump(mode="json"))
        return f"id: {self.sequence}\nevent: {self.event_type}\ndata: {data_str}\n\n"


class RunEventBroadcaster:
    """Manages event channels, subscriber queues, and durable buffering for active runs."""

    _instance: Optional[RunEventBroadcaster] = None

    def __init__(self) -> None:
        # run_id -> list[RunEvent]
        self._history: dict[str, list[RunEvent]] = {}
        # run_id -> list[asyncio.Queue[RunEvent]]
        self._subscribers: dict[str, list[asyncio.Queue[RunEvent]]] = {}
        # Global subscribers (across all runs)
        self._global_subscribers: list[asyncio.Queue[RunEvent]] = []
        # run_id -> sequence counter
        self._sequences: dict[str, int] = {}
        self._lock = asyncio.Lock()

    @classmethod
    def get_instance(cls) -> RunEventBroadcaster:
        if cls._instance is None:
            cls._instance = RunEventBroadcaster()
        return cls._instance

    def publish_sync(
        self,
        run_id: str,
        event_type: str,
        payload: Optional[dict[str, Any]] = None,
        session_id: str = "session-1",
    ) -> RunEvent:
        """Synchronously enqueue and broadcast an event."""
        seq = self._sequences.get(run_id, 0) + 1
        self._sequences[run_id] = seq

        event = RunEvent(
            run_id=run_id,
            session_id=session_id,
            sequence=seq,
            event_type=event_type,
            payload=payload or {},
        )

        if run_id not in self._history:
            self._history[run_id] = []
        self._history[run_id].append(event)
        # Keep buffer to last 200 events per run
        if len(self._history[run_id]) > 200:
            self._history[run_id] = self._history[run_id][-200:]

        # Dispatch to active queues
        queues = list(self._subscribers.get(run_id, [])) + list(self._global_subscribers)
        for q in queues:
            try:
                q.put_nowait(event)
            except Exception:
                pass

        return event

    async def publish(
        self,
        run_id: str,
        event_type: str,
        payload: Optional[dict[str, Any]] = None,
        session_id: str = "session-1",
    ) -> RunEvent:
        """Publish an event to all subscribers of a run."""
        async with self._lock:
            return self.publish_sync(run_id, event_type, payload, session_id)

    async def subscribe(
        self,
        run_id: str,
        from_sequence: int = 0,
    ) -> AsyncGenerator[RunEvent, None]:
        """Subscribe to live events for a run, with automatic catch-up of missed events."""
        queue: asyncio.Queue[RunEvent] = asyncio.Queue()

        # Register queue
        if run_id not in self._subscribers:
            self._subscribers[run_id] = []
        self._subscribers[run_id].append(queue)

        try:
            # 1. Replay missed events from history
            history = self._history.get(run_id, [])
            for past_event in history:
                if past_event.sequence > from_sequence:
                    yield past_event

            # 2. Yield real-time streamed events
            while True:
                try:
                    event = await queue.get()
                    yield event
                    queue.task_done()
                    # If run is terminated, finish generator after streaming terminal event
                    if event.event_type in {"agent.completed", "agent.failed", "agent.paused", "agent.cancelled"}:
                        break
                except asyncio.CancelledError:
                    break
        finally:
            if run_id in self._subscribers and queue in self._subscribers[run_id]:
                self._subscribers[run_id].remove(queue)

    def get_history(self, run_id: str) -> list[RunEvent]:
        """Retrieve complete recorded event history for a run."""
        return list(self._history.get(run_id, []))
