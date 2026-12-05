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
    should_hold_prefill,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
)
from sglang.srt.mem_cache.common import peek_uncached_len
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import (
    TreePathNodeInfo,
)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _hold(**overrides) -> bool:
    # A 22k-token prefill (2 s at 11k tok/s) that arrived at t=100: deadline t=102.
    values = dict(
        now=101.0,
        entry_time=100.0,
        uncached_tokens=22000,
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


class TestShouldHoldPrefill(CustomTestCase):
    def test_big_prefill_with_slack_is_held(self):
        self.assertTrue(_hold())

    def test_held_until_deadline_net_of_its_own_prefill_time(self):
        self.assertTrue(_hold(now=101.99))
        self.assertFalse(_hold(now=102.0))
        # 33k tokens take 3 s: the deadline moves to t=101.
        self.assertFalse(_hold(uncached_tokens=33000))

    def test_small_prefill_runs(self):
        self.assertTrue(_hold(uncached_tokens=8192))
        self.assertFalse(_hold(uncached_tokens=8191))

    def test_few_decoding_requests_run(self):
        self.assertTrue(_hold(num_decoding=8))
        self.assertFalse(_hold(num_decoding=7))

    def test_chunk_in_progress_runs(self):
        self.assertFalse(_hold(chunk_in_progress=True))


def _scheduler_with_waiting_head(entry_time: float) -> Scheduler:
    s = Scheduler.__new__(Scheduler)
    s._prefill_decode_interval_remaining = 0
    s._slack_held_prefill = None
    s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
    s.tree_cache = Mock()
    s.waiting_queue = [
        SimpleNamespace(
            rid="head", time_stats=SimpleNamespace(wait_queue_entry_time=entry_time)
        )
    ]
    return s


_DECODING_12 = SimpleNamespace(is_prefill_only=False, batch_size=lambda: 12)


class TestSchedulerSlackHook(CustomTestCase):
    def test_disabled_never_holds_nor_reads_the_tree(self):
        s = _scheduler_with_waiting_head(entry_time=1e12)
        with patch(
            "sglang.srt.managers.scheduler.peek_uncached_len", return_value=22000
        ) as peek:
            self.assertFalse(s._should_defer_prefill(_DECODING_12))
        peek.assert_not_called()

    def test_enabled_holds_then_logs_one_release(self):
        s = _scheduler_with_waiting_head(entry_time=1e12)
        with (
            envs.SGLANG_ENABLE_PREFILL_SLACK_DEFERRAL.override(True),
            patch(
                "sglang.srt.managers.scheduler.peek_uncached_len", return_value=22000
            ),
        ):
            self.assertTrue(s._should_defer_prefill(_DECODING_12))
            self.assertTrue(s._should_defer_prefill(_DECODING_12))
            s.waiting_queue[0].time_stats.wait_queue_entry_time = 0.0
            with self.assertLogs("sglang.srt.managers.scheduler", "INFO") as logs:
                self.assertFalse(s._should_defer_prefill(_DECODING_12))
                self.assertFalse(s._should_defer_prefill(_DECODING_12))
        self.assertEqual(len(logs.records), 1)
        self.assertIn("rid='head'", logs.output[0])
        self.assertIn("uncached_tokens=22000", logs.output[0])


class _PathTreeCore:
    """One root path of nodes ending at `ends`; answers read-only queries only."""

    def __init__(self, ends, states, matched_len):
        self.path = tuple(
            TreePathNodeInfo(
                node_id=i + 1,
                parent_id=i,
                path_start=start,
                path_end=end,
                full_value_len=end - start,
                num_children=1,
            )
            for i, (start, end) in enumerate(zip((0,) + ends[:-1], ends))
        )
        self.states = states
        self.matched_len = matched_len

    def match_full_device_prefix(self, key):
        return self.matched_len, self.path[-1].node_id, self.path[-1].path_end

    def collect_path_info(self, end_node_ids):
        return (self.path,)

    def get_component_device_value(self, node_id, component_type):
        assert component_type == ComponentType.MAMBA
        return 7 if self.states[node_id - 1] else None

    def match_prefix(self, params):
        raise AssertionError("the peek must not run the mutating match")


def _req(num_tokens: int):
    return SimpleNamespace(
        origin_input_ids=array("q", range(num_tokens)),
        output_ids=array("q"),
        extra_key=None,
        cache_salt=None,
        _user_cache_salt=None,
        media_prefix_identity=None,
        _compute_max_prefix_len=lambda n: n - 1,
    )


class TestPeekUncachedLen(CustomTestCase):
    def test_hybrid_prefix_ends_at_the_deepest_whole_node_with_a_state(self):
        # KV matches into the third node; the second node holds KV without a state.
        core = _PathTreeCore(
            ends=(8192, 20480, 24576), states=(True, False, True), matched_len=22000
        )
        tree_cache = SimpleNamespace(
            tree_core=core,
            is_mamba_enabled=True,
            window_reprefill_tail_tokens=lambda req: 0,
        )
        self.assertEqual(peek_uncached_len(_req(25000), tree_cache), 25000 - 8192)


if __name__ == "__main__":
    unittest.main()
