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
    big_prefill_to_hold,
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


# 2 s of prefill at 11k tok/s, entered at t=100: alone, its deadline is t=102.
_BIG = (100.0, 22000)


def _decide(waiting, **overrides):
    values = dict(
        now=101.0,
        num_waiting=MAX_WAITING_REQS,
        num_decoding=12,
        chunk_in_progress=False,
        min_decode_reqs=8,
        min_uncached_tokens=8192,
        ttft_target_s=5.0,
        prefill_tokens_per_s=11000.0,
        margin_s=1.0,
    )
    values.update(overrides)
    return big_prefill_to_hold(waiting=waiting, **values)


def _read_only(*requests):
    yield from requests
    raise AssertionError("read a waiting request the decision does not need")


class TestBigPrefillToHold(CustomTestCase):
    def test_single_big_is_held_while_small_ones_wait(self):
        waiting = [(100.2, 1500), _BIG, (100.5, 1500)]
        self.assertEqual(_decide(waiting), (1, "hold"))

    def test_second_big_arrival_releases(self):
        self.assertEqual(_decide([_BIG, (100.5, 21000)]), (None, "other_big"))

    def test_deadline_counts_its_own_prefill_and_the_small_ones_passing_it(self):
        self.assertEqual(_decide([_BIG], now=101.99), (0, "hold"))
        self.assertEqual(_decide([_BIG], now=102.0), (None, "deadline"))
        # 11k small tokens (1 s) run first: the deadline moves to t=101.
        small = [(100.5, 5500), (100.6, 5500)]
        self.assertEqual(_decide([_BIG, *small], now=100.99), (0, "hold"))
        self.assertEqual(_decide([_BIG, *small], now=101.0), (None, "deadline"))

    def test_big_starts_at_min_uncached_tokens(self):
        self.assertEqual(_decide([(100.0, 8192)]), (0, "hold"))
        self.assertEqual(_decide([(100.0, 8191)]), (None, "no_big"))

    def test_cheap_checks_read_no_waiting_request(self):
        self.assertEqual(_decide([_BIG], num_decoding=8), (0, "hold"))
        for overrides, reason in (
            (dict(chunk_in_progress=True), "chunk"),
            (dict(num_decoding=7), "decoders"),
            (dict(num_waiting=MAX_WAITING_REQS + 1), "queue"),
        ):
            self.assertEqual(_decide(_read_only(), **overrides), (None, reason))


def _waiting_req(rid: str, entry_time: float = 1e12):
    return SimpleNamespace(
        rid=rid, time_stats=SimpleNamespace(wait_queue_entry_time=entry_time)
    )


def _scheduler_with_waiting(*reqs) -> Scheduler:
    s = Scheduler.__new__(Scheduler)
    s._slack_held_prefill = None
    s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
    s.tree_cache = Mock()
    s.waiting_queue = list(reqs)
    return s


_DECODING_12 = SimpleNamespace(is_prefill_only=False, batch_size=lambda: 12)
_PEEK = "sglang.srt.managers.scheduler.peek_uncached_len"


def _peek_by_rid(req, tree_cache):
    return 1500 if req.rid.startswith("small") else 22000


class TestSchedulerSlackHold(CustomTestCase):
    def test_disabled_holds_nothing_nor_reads_the_tree(self):
        s = _scheduler_with_waiting(_waiting_req("big"))
        with patch(_PEEK, side_effect=_peek_by_rid) as peek:
            self.assertIsNone(s._held_prefill_within_slack(_DECODING_12))
        peek.assert_not_called()

    def test_holds_the_big_request_then_logs_why_it_was_released(self):
        big, small = _waiting_req("big"), _waiting_req("small")
        s = _scheduler_with_waiting(small, big)
        with (
            envs.SGLANG_ENABLE_PREFILL_SLACK_DEFERRAL.override(True),
            patch(_PEEK, side_effect=_peek_by_rid),
        ):
            self.assertIs(s._held_prefill_within_slack(_DECODING_12), big)
            self.assertIs(s._held_prefill_within_slack(_DECODING_12), big)
            s.waiting_queue.append(_waiting_req("big2"))
            with self.assertLogs("sglang.srt.managers.scheduler", "INFO") as logs:
                self.assertIsNone(s._held_prefill_within_slack(_DECODING_12))
                self.assertIsNone(s._held_prefill_within_slack(_DECODING_12))
        self.assertEqual(len(logs.records), 1)
        for field in ("rid='big'", "reason=other_big", "uncached_tokens=22000"):
            self.assertIn(field, logs.output[0])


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
