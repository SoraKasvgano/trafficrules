from __future__ import annotations

import unittest

from trafficrules.concurrency import DropOldestQueue


class ConcurrencyTest(unittest.TestCase):
    def test_drop_oldest_queue_keeps_recent_items(self) -> None:
        queue = DropOldestQueue[int](maxsize=2)
        queue.put(1)
        queue.put(2)
        queue.put(3)

        stats = queue.stats()
        self.assertEqual(stats.size, 2)
        self.assertEqual(stats.dropped, 1)
        self.assertEqual(queue.get(timeout=0.1), 2)
        self.assertEqual(queue.get(timeout=0.1), 3)


if __name__ == "__main__":
    unittest.main()

