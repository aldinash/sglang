import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.prefill_slack_deferral import (
    MAX_WAITING_REQS,
    should_hold_prefill,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
)
from sglang.srt.mem_cache.common import peek_uncached_len
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import (
    build_fixture,
    match_prefix,
    node_children,
)
from sglang.test.kits.unified_radix_cache.mixins import UnifiedRadixCacheFixtures

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _hold(**overrides) -> bool:
    # A 22k-token prefill (2 s at 11k tok/s) that arrived at t=100: deadline t=102.
    values = dict(
        now=101.0,
        waiting=[(100.0, 22000)],
        num_decoding=12,
        chunk_in_progress=False,
        min_decode_reqs=8,
        min_uncached_tokens=8192,
        ttft_target_s=5.0,
        prefill_tokens_per_s=11000.0,
        margin_s=1.0,
    )
    values.update(overrides)
    return should_hold_prefill(**values)


def _read_only(*requests):
    yield from requests
    raise AssertionError("read a waiting request the decision does not need")


class TestShouldHoldPrefill(CustomTestCase):
    def test_big_prefill_with_slack_is_held(self):
        self.assertTrue(_hold())

    def test_held_until_deadline_net_of_its_own_prefill_time(self):
        self.assertTrue(_hold(now=101.99))
        self.assertFalse(_hold(now=102.0))
        # 33k tokens take 3 s: the deadline moves to t=101.
        self.assertFalse(_hold(waiting=[(100.0, 33000)]))

    def test_queued_arrival_counts_the_prefill_ahead_of_it(self):
        # A (21k) alone may wait until t=2.09; B (21k, t=1) prefills after A,
        # so both must start by t=1.18.
        a, b = (0.0, 21000), (1.0, 21000)
        self.assertTrue(_hold(now=1.5, waiting=[a]))
        self.assertFalse(_hold(now=1.5, waiting=[a, b]))

    def test_small_head_runs_without_reading_the_rest(self):
        self.assertTrue(_hold(waiting=[(100.0, 8192)]))
        self.assertFalse(_hold(waiting=_read_only((100.0, 8191))))

    def test_few_decoding_requests_run_without_reading_the_queue(self):
        self.assertTrue(_hold(num_decoding=8))
        self.assertFalse(_hold(num_decoding=7, waiting=_read_only()))

    def test_chunk_in_progress_runs_without_reading_the_queue(self):
        self.assertFalse(_hold(chunk_in_progress=True, waiting=_read_only()))

    def test_empty_queue_runs(self):
        self.assertFalse(_hold(waiting=[]))


def _scheduler_with_waiting(num_waiting: int, entry_time: float) -> Scheduler:
    s = Scheduler.__new__(Scheduler)
    s._prefill_decode_interval_remaining = 0
    s._slack_held_prefill = None
    s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
    s.tree_cache = Mock()
    s.waiting_queue = [
        SimpleNamespace(
            rid=f"r{i}", time_stats=SimpleNamespace(wait_queue_entry_time=entry_time)
        )
        for i in range(num_waiting)
    ]
    return s


_DECODING_12 = SimpleNamespace(is_prefill_only=False, batch_size=lambda: 12)
_PEEK = "sglang.srt.managers.scheduler.peek_uncached_len"


class TestSchedulerSlackHook(CustomTestCase):
    def test_disabled_never_holds_nor_reads_the_tree(self):
        s = _scheduler_with_waiting(1, entry_time=1e12)
        with patch(_PEEK, return_value=22000) as peek:
            self.assertFalse(s._should_defer_prefill(_DECODING_12))
        peek.assert_not_called()

    def test_long_queue_never_holds_nor_reads_the_tree(self):
        s = _scheduler_with_waiting(MAX_WAITING_REQS + 1, entry_time=1e12)
        with (
            envs.SGLANG_ENABLE_PREFILL_SLACK_DEFERRAL.override(True),
            patch(_PEEK, return_value=100) as peek,
        ):
            self.assertFalse(s._should_defer_prefill(_DECODING_12))
        peek.assert_not_called()

    def test_enabled_holds_then_logs_one_release(self):
        s = _scheduler_with_waiting(1, entry_time=1e12)
        with (
            envs.SGLANG_ENABLE_PREFILL_SLACK_DEFERRAL.override(True),
            patch(_PEEK, return_value=22000),
        ):
            self.assertTrue(s._should_defer_prefill(_DECODING_12))
            self.assertTrue(s._should_defer_prefill(_DECODING_12))
            s.waiting_queue[0].time_stats.wait_queue_entry_time = 0.0
            with self.assertLogs("sglang.srt.managers.scheduler", "INFO") as logs:
                self.assertFalse(s._should_defer_prefill(_DECODING_12))
                self.assertFalse(s._should_defer_prefill(_DECODING_12))
        self.assertEqual(len(logs.records), 1)
        self.assertIn("rid='r0'", logs.output[0])
        self.assertIn("uncached_tokens=22000", logs.output[0])


def _num_nodes(cache, node_id) -> int:
    return 1 + sum(_num_nodes(cache, c) for c in node_children(cache, node_id))


class TestPeekUncachedLen(UnifiedRadixCacheFixtures, CustomTestCase):
    cfg = CacheConfig(
        page_size=1,
        components=(ComponentType.FULL, ComponentType.MAMBA),
        kv_size=512,
        max_context_len=256,
        mamba_cache_size=16,
    )

    def test_peek_equals_the_admission_extend_without_splitting(self):
        with patch(
            "sglang.test.kits.unified_radix_cache.fixtures.get_device",
            return_value="cpu",
        ):
            cache, allocator, pool = build_fixture(self.cfg)
        a = list(range(1, 33))
        b = list(range(100, 116))
        c = list(range(200, 212))
        d = list(range(300, 304))
        self._insert(cache, allocator, pool, a)
        self._insert(cache, allocator, pool, a + b)
        self._insert(cache, allocator, pool, a + b + d)
        # a + b keeps its KV but loses its state.
        ab = match_prefix(cache, a + b).best_match_node
        self._evict_device_component(cache, ab, ComponentType.MAMBA)

        # State at the leaf; KV without a state; a match ending inside a node.
        for tokens, uncached in (
            (a + b + d + c, 12),
            (a + b + c, 28),
            (a + b + d[:2] + c, 30),
        ):
            req = self._make_req(pool)
            req.origin_input_ids = array("q", tokens)
            num_nodes = _num_nodes(cache, cache.root_node_handle())
            self.assertEqual(peek_uncached_len(req, cache), uncached)
            self.assertEqual(_num_nodes(cache, cache.root_node_handle()), num_nodes)
            req.init_next_round_input(cache, cow_mamba=False)
            self.assertEqual(len(tokens) - req.prefix_len, uncached)


if __name__ == "__main__":
    unittest.main()
