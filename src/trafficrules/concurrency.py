from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from typing import Generic, TypeVar


T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class QueueStats:
    size: int
    dropped: int


class DropOldestQueue(Generic[T]):
    """固定长度队列，满了就丢弃最旧项，适合实时视频流。

    实时系统宁可跳过旧帧，也不要越积越慢；证据片段由环形缓存保底。
    """

    def __init__(self, maxsize: int) -> None:
        if maxsize <= 0:
            raise ValueError("队列长度必须大于 0")
        self._queue: queue.Queue[T] = queue.Queue(maxsize=maxsize)
        self._lock = threading.Lock()
        self._dropped = 0

    def put(self, item: T) -> None:
        with self._lock:
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                    self._dropped += 1
                except queue.Empty:
                    pass
            self._queue.put_nowait(item)

    def get(self, timeout: float | None = None) -> T:
        return self._queue.get(timeout=timeout)

    def stats(self) -> QueueStats:
        with self._lock:
            return QueueStats(size=self._queue.qsize(), dropped=self._dropped)

