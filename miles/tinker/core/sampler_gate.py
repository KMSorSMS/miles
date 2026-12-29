"""Writer-preferring reader-writer gate coordinating concurrent sampling with exclusive weight syncs.

Lock hierarchy (never inverted):
    TinkerService._trainer_lock -> SamplerGate.exclusive() -> runtime.<op>()

All counter and Event transitions are synchronous (zero awaits inside finally blocks),
so task cancellation cannot leak reader/writer counts.
"""

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Protocol


class SamplerGateProtocol(Protocol):
    @asynccontextmanager
    async def reader(
        self,
        *,
        ensure_sampling_owner: Callable[[], Awaitable[None]] | None = None,
    ):
        yield

    @asynccontextmanager
    async def exclusive(
        self,
        *,
        drain_timeout_s: float | None = None,
        on_drain_timeout: Callable[[], Awaitable[None]] | None = None,
    ):
        yield


class NoopSamplerGate:
    """Zero-overhead gate used by Multi-LoRA where adapter snapshots coexist concurrently."""

    @property
    def active_readers(self) -> int:
        return 0

    @property
    def writer_active(self) -> bool:
        return False

    @property
    def waiting_writers(self) -> int:
        return 0

    @asynccontextmanager
    async def reader(
        self,
        *,
        ensure_sampling_owner: Callable[[], Awaitable[None]] | None = None,
    ):
        yield

    @asynccontextmanager
    async def exclusive(
        self,
        *,
        drain_timeout_s: float | None = None,
        on_drain_timeout: Callable[[], Awaitable[None]] | None = None,
    ):
        yield


class SamplerGate:
    """Writer-preferring async RW gate for Full-FT weight sync and colocated GPU handoff."""

    def __init__(self, *, needs_sampling_transition: Callable[[], bool] | None = None) -> None:
        self._needs_sampling_transition = needs_sampling_transition
        self._active_readers = 0
        self._waiting_writers = 0
        self._writer_active = False
        self._no_writer_event = asyncio.Event()
        self._no_writer_event.set()
        self._writer_free_event = asyncio.Event()
        self._writer_free_event.set()
        self._readers_drained_event = asyncio.Event()
        self._readers_drained_event.set()

    @property
    def active_readers(self) -> int:
        return self._active_readers

    @property
    def writer_active(self) -> bool:
        return self._writer_active

    @property
    def waiting_writers(self) -> int:
        return self._waiting_writers

    @asynccontextmanager
    async def reader(
        self,
        *,
        ensure_sampling_owner: Callable[[], Awaitable[None]] | None = None,
    ):
        """Acquire a concurrent sampling slot; blocks while any exclusive writer is active or waiting."""
        while True:
            if self._needs_sampling_transition is not None and self._needs_sampling_transition():
                # Transition happens BEFORE acquiring any gate slot so the caller can acquire
                # _trainer_lock -> gate.exclusive() -> runtime.ensure_gpu_owner("sampling")
                # without inverting the lock hierarchy.
                if ensure_sampling_owner is not None:
                    await ensure_sampling_owner()
            if self._writer_active or self._waiting_writers > 0:
                await self._no_writer_event.wait()
                continue
            if self._needs_sampling_transition is not None and self._needs_sampling_transition():
                continue
            self._active_readers += 1
            self._readers_drained_event.clear()
            break
        try:
            yield
        finally:
            self._active_readers -= 1
            if self._active_readers == 0:
                self._readers_drained_event.set()

    @asynccontextmanager
    async def exclusive(
        self,
        *,
        drain_timeout_s: float | None = None,
        on_drain_timeout: Callable[[], Awaitable[None]] | None = None,
    ):
        """Block new readers immediately, drain active readers, then grant exclusive access."""
        self._waiting_writers += 1
        self._no_writer_event.clear()
        try:
            while self._writer_active:
                await self._writer_free_event.wait()
            self._writer_active = True
            self._writer_free_event.clear()
        except BaseException:
            self._waiting_writers -= 1
            if not self._writer_active and self._waiting_writers == 0:
                self._no_writer_event.set()
            raise
        self._waiting_writers -= 1

        try:
            if self._active_readers > 0:
                if drain_timeout_s is None:
                    await self._readers_drained_event.wait()
                else:
                    try:
                        await asyncio.wait_for(self._readers_drained_event.wait(), timeout=drain_timeout_s)
                    except asyncio.TimeoutError:
                        if on_drain_timeout is not None:
                            post_abort_timeout_s = max(min(drain_timeout_s, 30.0), 0.1)
                            try:
                                await asyncio.wait_for(on_drain_timeout(), timeout=post_abort_timeout_s)
                                await asyncio.wait_for(
                                    self._readers_drained_event.wait(), timeout=post_abort_timeout_s
                                )
                            except asyncio.TimeoutError as exc:
                                raise TimeoutError(
                                    f"active sampling readers did not finish after abort within {post_abort_timeout_s:.1f}s"
                                ) from exc
                        else:
                            raise
            yield
        finally:
            self._writer_active = False
            self._writer_free_event.set()
            if self._waiting_writers == 0:
                self._no_writer_event.set()
