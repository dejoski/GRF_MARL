from concurrent.futures import ThreadPoolExecutor
import unittest
from unittest.mock import patch

from easydict import EasyDict
import numpy as np

from light_malib.buffer.table import Table
from light_malib.utils.metric import SlidingMetric
from light_malib.utils.timer import Timer


def table(capacity=3, limit=1, **rate):
    return Table(EasyDict(capacity=capacity, sample_max_usage=limit,
                          sampler_type="lulrf", rate_limiter_cfg=rate))


class ReplayTests(unittest.TestCase):
    def test_usage_eviction_also_removes_fifo_entry(self):
        buffer = table()
        buffer.write(["a", "b", "c"])
        with patch.object(buffer.sampler, "sample", return_value=np.array([1])):
            self.assertEqual(buffer.read(1), ["b"])
        buffer.write(["d"])
        buffer.write(["e", "f"])
        self.assertEqual(set(buffer.data), {"d", "e", "f"})
        self.assertEqual(len(buffer.used_indices), 3)
        self.assertEqual(buffer.total_evict, 3)

    def test_bounded_metadata_under_reuse(self):
        buffer = table(1)
        for i in range(100):
            buffer.write([i])
            self.assertEqual(buffer.read(1), [i])
            self.assertFalse(buffer.used_indices)
            self.assertEqual(buffer.avail_indices.qsize(), 1)

    def test_equal_shape_arrays_remain_individual_samples(self):
        buffer = table(2)
        buffer.write(np.arange(6).reshape(2, 3))
        self.assertEqual(len(buffer.read(2)[0]), 3)

    def test_rate_ceiling_and_nonblocking_read(self):
        buffer = table(1, None, r_w_ratio=2)
        self.assertIsNone(buffer.read(1, timeout=0))
        buffer.write([1])
        self.assertEqual(buffer.read(1, timeout=0), [1])
        self.assertEqual(buffer.read(1, timeout=0), [1])
        self.assertIsNone(buffer.read(1, timeout=0))

    def test_sampler_exception_releases_lock(self):
        buffer = table(1)
        buffer.write([1])
        with patch.object(buffer.sampler, "sample", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                buffer.read(1, timeout=0.1)
        self.assertEqual(buffer.read(1, timeout=0.1), [1])

    def test_readers_do_not_consume_the_same_slot_twice(self):
        buffer = table(16)
        buffer.write(list(range(16)))
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda _: buffer.read(1, timeout=0.1), range(16)))
        self.assertEqual(sorted(row[0] for row in results), list(range(16)))
        self.assertEqual(buffer.read_num, 16)

    def test_prefilled_window_rolls_forward(self):
        metric = SlidingMetric(window_size=2, init_list=[1, 2, 3])
        self.assertEqual(metric.mean(), 2.5)
        metric.update(4)
        self.assertEqual(metric.mean(), 3.5)
        with self.assertRaises(ValueError):
            SlidingMetric(window_size=0)

    def test_timer_counts_differences_separately_from_duration(self):
        timer = Timer()
        timer.timestamps.update(start=1, mid=3, stop=7)
        timer.diff("start", "mid", "step")
        timer.diff("mid", "stop", "step")
        self.assertEqual(timer.elapse("step", "sum"), 6)
        self.assertIsNone(timer.elapse("unused"))
        self.assertEqual(timer.mean_elapses, {"step": 3})
