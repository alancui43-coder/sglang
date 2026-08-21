import asyncio
import unittest

from sglang.srt.utils.aio_rwlock import RWLock
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="default")


class TestRWLock(unittest.IsolatedAsyncioTestCase):
    async def test_is_locked_reflects_state(self):
        lock = RWLock()
        self.assertFalse(await lock.is_locked())

        async with lock.reader_lock:
            self.assertTrue(await lock.is_locked())
        self.assertFalse(await lock.is_locked())

        async with lock.writer_lock:
            self.assertTrue(await lock.is_locked())
        self.assertFalse(await lock.is_locked())

    async def test_readers_run_concurrently(self):
        lock = RWLock()
        entered = asyncio.Event()
        release = asyncio.Event()

        async def first_reader():
            async with lock.reader_lock:
                entered.set()
                await release.wait()

        async def second_reader():
            async with lock.reader_lock:
                return "acquired"

        task = asyncio.create_task(first_reader())
        await entered.wait()
        # The second reader must not be blocked by the first one.
        self.assertEqual(
            await asyncio.wait_for(second_reader(), timeout=1.0), "acquired"
        )
        release.set()
        await task

    async def test_writer_excludes_readers(self):
        lock = RWLock()
        writer_entered = asyncio.Event()
        release_writer = asyncio.Event()
        reader_done = False

        async def writer():
            async with lock.writer_lock:
                writer_entered.set()
                await release_writer.wait()

        async def reader():
            nonlocal reader_done
            async with lock.reader_lock:
                reader_done = True

        writer_task = asyncio.create_task(writer())
        await writer_entered.wait()
        reader_task = asyncio.create_task(reader())

        with self.assertRaises(asyncio.TimeoutError):
            await asyncio.wait_for(asyncio.shield(reader_task), timeout=0.05)
        self.assertFalse(reader_done)

        release_writer.set()
        await asyncio.gather(writer_task, reader_task)
        self.assertTrue(reader_done)

    async def test_writers_are_mutually_exclusive(self):
        lock = RWLock()
        active_writers = 0
        max_active_writers = 0

        async def writer():
            nonlocal active_writers, max_active_writers
            async with lock.writer_lock:
                active_writers += 1
                max_active_writers = max(max_active_writers, active_writers)
                await asyncio.sleep(0)
                active_writers -= 1

        await asyncio.gather(*[writer() for _ in range(5)])
        self.assertEqual(max_active_writers, 1)
        self.assertFalse(await lock.is_locked())

    async def test_waiting_writer_blocks_new_readers(self):
        lock = RWLock()
        order = []
        first_reader_entered = asyncio.Event()
        release_first_reader = asyncio.Event()
        writer_waiting = asyncio.Event()

        async def first_reader():
            async with lock.reader_lock:
                first_reader_entered.set()
                await release_first_reader.wait()
                order.append("reader1")

        async def writer():
            writer_waiting.set()
            async with lock.writer_lock:
                order.append("writer")

        async def late_reader():
            async with lock.reader_lock:
                order.append("reader2")

        reader1_task = asyncio.create_task(first_reader())
        await first_reader_entered.wait()

        writer_task = asyncio.create_task(writer())
        await writer_waiting.wait()
        # Let the writer register itself as a waiting writer.
        await asyncio.sleep(0.05)

        reader2_task = asyncio.create_task(late_reader())
        await asyncio.sleep(0.05)
        # Writer fairness: the late reader must wait behind the queued writer.
        self.assertEqual(order, [])

        release_first_reader.set()
        await asyncio.gather(reader1_task, writer_task, reader2_task)
        self.assertEqual(order, ["reader1", "writer", "reader2"])

    async def test_lock_released_on_exception(self):
        lock = RWLock()

        with self.assertRaises(ValueError):
            async with lock.writer_lock:
                raise ValueError("boom")
        self.assertFalse(await lock.is_locked())

        with self.assertRaises(ValueError):
            async with lock.reader_lock:
                raise ValueError("boom")
        self.assertFalse(await lock.is_locked())

        # The lock is still usable afterwards.
        async with lock.writer_lock:
            pass

    async def test_manual_acquire_release(self):
        lock = RWLock()

        await lock.acquire_reader()
        await lock.acquire_reader()
        self.assertTrue(await lock.is_locked())
        await lock.release_reader()
        self.assertTrue(await lock.is_locked())
        await lock.release_reader()
        self.assertFalse(await lock.is_locked())

        await lock.acquire_writer()
        self.assertTrue(await lock.is_locked())
        await lock.release_writer()
        self.assertFalse(await lock.is_locked())

    async def test_readers_and_writers_never_overlap(self):
        lock = RWLock()
        active_readers = 0
        writer_active = False
        violations = []

        async def reader():
            nonlocal active_readers
            async with lock.reader_lock:
                active_readers += 1
                if writer_active:
                    violations.append("reader saw active writer")
                await asyncio.sleep(0)
                active_readers -= 1

        async def writer():
            nonlocal writer_active
            async with lock.writer_lock:
                if active_readers != 0 or writer_active:
                    violations.append("writer saw concurrent access")
                writer_active = True
                await asyncio.sleep(0)
                writer_active = False

        tasks = [reader() if i % 3 else writer() for i in range(12)]
        await asyncio.gather(*tasks)
        self.assertEqual(violations, [])
        self.assertFalse(await lock.is_locked())


if __name__ == "__main__":
    unittest.main()
