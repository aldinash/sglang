"""CPU tests for SGLANG_CACHE_ACCOUNTING_LOG telemetry."""

import json
import os
import tempfile
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.unified_cache import accounting
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

FULL, MAMBA = 0, 2


class _Cd:
    def __init__(self, value=None, lock_ref=0):
        self.value = value
        self.lock_ref = lock_ref


class _Node:
    _next_id = 1

    def __init__(self, parent, full_len, state=False, full_lock=0):
        self.id = _Node._next_id
        _Node._next_id += 1
        self.children = {}
        full = list(range(full_len)) if full_len else None
        self.component_data = [_Cd(full, full_lock), _Cd(), _Cd([7] if state else None)]
        if parent is not None:
            parent.children[self.id] = self


class _StubTreeCore:
    def __init__(self):
        self.root_node = _Node(None, 0)

    def slot_id(self, family):
        return {"token": FULL, "state": MAMBA}[family]

    def component_of(self, family):
        return SimpleNamespace(mamba_checkpoint_grid=64)


class _LogTestCase(CustomTestCase):
    def setUp(self):
        fd, self.path = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        self.addCleanup(os.remove, self.path)

    def records(self, rec_type):
        with open(self.path) as f:
            return [r for r in map(json.loads, f) if r["type"] == rec_type]


class TestAccountingStub(_LogTestCase):
    def setUp(self):
        super().setUp()
        tree_cache = SimpleNamespace(tree_core=_StubTreeCore(), page_size=1)
        self.acct = accounting.CacheAccounting(
            path=self.path,
            tree_cache=tree_cache,
            request_lists=dict,
            pool_stats_observer=None,
            interval_s=1.0,
        )
        self.root = tree_cache.tree_core.root_node

    def checkpoint(self, node, rid):
        req = SimpleNamespace(rid=rid, last_node=node.id, origin_input_ids=[0] * 700)
        self.acct.on_checkpoint(req, is_finished=True)

    def test_census_reachable_orphaned_and_owner(self):
        p = _Node(self.root, 4)
        a = _Node(p, 4, state=True)
        _Node(a, 8)  # no state at or below: orphaned
        b = _Node(p, 4, state=True, full_lock=1)
        # A FULL tombstone above a state cuts the path.
        _Node(_Node(self.root, 0), 4, state=True)
        self.checkpoint(a, "eval-1-s3-t0")
        self.checkpoint(b, "eval-1-s9-t0")

        kv, state, sessions = self.acct._census()
        self.assertEqual(
            (kv["cached"], kv["reachable"], kv["orphaned"], kv["locked"]),
            (24, 12, 12, 4),
        )
        self.assertEqual((state["cached"], state["unreachable"]), (3, 1))
        self.assertEqual(sessions["n"], 2)
        self.assertEqual(sessions["top"]["s3"], {"kv": 4, "orphaned": 0, "states": 1})
        self.assertEqual(sessions["top"]["shared"]["kv"], 4)
        self.assertEqual(sessions["top"]["untagged"]["orphaned"], 12)

    def test_evict_record_and_counters(self):
        full_first = _Node(self.root, 8, state=True)
        state_first = _Node(self.root, 4, state=True)
        self.checkpoint(full_first, "eval-1-s3-t0")
        # Either eviction order still counts the FULL victim as having had a state.
        self.acct.fold_victims("other")
        self.acct.on_component_evict(full_first, FULL, 8)
        self.acct.on_component_evict(full_first, MAMBA, 1)
        state_first.component_data[MAMBA].value = None
        self.acct.on_component_evict(state_first, MAMBA, 1)
        self.acct.on_component_evict(state_first, FULL, 4)
        self.acct.on_evict()
        self.acct.on_evict()
        self.acct.on_component_evict(_Node(self.root, 2, state=True), MAMBA, 1)
        self.acct.fold_victims("path_trim")

        (rec,) = self.records("evict")
        self.assertEqual(
            (rec["full_tokens"], rec["full_tokens_with_state"], rec["state_slots"]),
            (12, 12, 2),
        )
        self.assertEqual(rec["sessions"]["s3"]["full_tokens"], 8)
        self.assertIsNotNone(rec["sessions"]["s3"]["idle_s"])
        self.assertEqual(rec["sessions"]["untagged"]["full_tokens"], 4)
        since = self.acct._evicted_since_last
        self.assertEqual(
            (since["empty_evicts"], since["path_trim_state_slots"]), (1, 1)
        )

    def test_match_reason(self):
        cases = [
            (0, 0, 1000, "no_kv"),
            (100, 100, 1000, "prefix_not_in_tree"),
            (999, 999, 1000, "none"),
            (950, 999, 1000, "end_of_turn_grid"),
            (950, 999, None, "end_of_turn_grid"),
            (500, 999, 1000, "kv_without_state"),
        ]
        for usable, kv, prev, reason in cases:
            with self.subTest(usable=usable, kv=kv, prev=prev):
                got = accounting.match_reason(
                    usable=usable, kv=kv, prev_prompt_len=prev, grid=64
                )
                self.assertEqual(got, reason)

    def test_match_record_uses_previous_turn(self):
        self.checkpoint(_Node(self.root, 4), "eval-0-s4-t0")
        req = SimpleNamespace(
            rid="eval-0-s4-t1",
            prefix_len=640,
            full_kv_hit_length=896,
            full_untruncated_fill_ids=[0] * 1200,
            host_hit_length=0,
            is_retracted=False,
        )
        self.acct.on_admitted([req])
        (rec,) = self.records("match")
        self.assertEqual((rec["session"], rec["turn"]), ("s4", 1))
        self.assertEqual(rec["prev_prompt_len"], 700)
        self.assertEqual(rec["reason"], "kv_without_state")


class TestAccountingUnifiedRadixCache(_LogTestCase):
    def setUp(self):
        super().setUp()
        from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
        from sglang.test.kits.unified_radix_cache.config import CacheConfig
        from sglang.test.kits.unified_radix_cache.fixtures import build_fixture

        cfg = CacheConfig(
            components=(ComponentType.FULL, ComponentType.MAMBA),
            kv_size=64,
            mamba_cache_size=8,
        )
        with patch(
            "sglang.test.kits.unified_radix_cache.fixtures.get_device",
            return_value="cpu",
        ):
            self.cache, self.allocator, self.pool = build_fixture(cfg)
        self.pool_stats = SimpleNamespace(mamba_capacity=None)
        observer = SimpleNamespace(
            get_pool_stats=lambda: self.pool_stats, session_held_tokens=lambda: 0
        )
        with envs.SGLANG_CACHE_ACCOUNTING_LOG.override(self.path):
            accounting.start(
                tree_cache=self.cache,
                request_lists=dict,
                pool_stats_observer=observer,
            )
        self.addCleanup(setattr, accounting, "ACCOUNTING", None)
        self.acct = accounting.ACCOUNTING

    def insert(self, tokens, with_state):
        from sglang.srt.managers.req import Req
        from sglang.srt.mem_cache.base_prefix_cache import InsertParams
        from sglang.srt.mem_cache.radix_cache import RadixKey
        from sglang.srt.mem_cache.static_kv_storage import acquire_rows
        from sglang.srt.sampling.sampling_params import SamplingParams

        value = self.allocator.alloc(len(tokens))
        params = InsertParams(key=RadixKey(array("q", tokens)), value=value)
        if with_state:
            req = Req(
                rid=f"state-{len(tokens)}",
                origin_input_text="",
                origin_input_ids=array("q"),
                sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
            )
            acquire_rows(self.pool, self.pool.state, [req])
            params.mamba_value = req.kv.mamba_pool_idx.unsqueeze(0)
        else:
            params.allow_missing_mamba = True
        self.cache.insert(params)

    def node_id(self, tokens):
        from sglang.srt.mem_cache.radix_cache import RadixKey

        _, node_id, _ = self.cache.tree_core.match_full_device_prefix(
            RadixKey(array("q", tokens))
        )
        return node_id

    def test_evictions_orphan_kv_and_are_attributed(self):
        from sglang.srt.mem_cache.base_prefix_cache import EvictParams

        # root -> P[1..4] -> X[5..8](state) -> L[9..16]
        #                 -> Z[30..33](state)
        self.insert(list(range(1, 9)), with_state=True)
        self.insert(list(range(1, 17)), with_state=False)
        z_tokens = [1, 2, 3, 4, 30, 31, 32, 33]
        self.insert(z_tokens, with_state=True)
        kv = self.acct._census()[0]
        self.assertEqual((kv["cached"], kv["reachable"], kv["orphaned"]), (20, 12, 8))

        # With Z locked, the state walk tombstones X: X joins L as orphaned.
        lock = self.cache.inc_lock_ref(self.node_id(z_tokens))
        self.cache.evict(EvictParams(mamba_num=1))
        kv = self.acct._census()[0]
        self.assertEqual((kv["reachable"], kv["orphaned"]), (8, 12))
        rec = self.records("evict")[-1]
        self.assertEqual((rec["state_slots"], rec["full_tokens"]), (1, 0))

        # The only unlocked FULL leaf is L, which never had a state.
        self.cache.evict(EvictParams(num_tokens=8))
        rec = self.records("evict")[-1]
        self.assertEqual((rec["full_tokens"], rec["full_tokens_with_state"]), (8, 0))
        self.cache.dec_lock_ref(self.node_id(z_tokens), lock.to_dec_params())

    def test_snapshot_kv_residual_is_zero(self):
        self.insert(list(range(1, 9)), with_state=True)
        self.pool_stats.full_capacity = self.allocator.size
        self.pool_stats.full_available_size = self.allocator.available_size()
        self.acct.maybe_snapshot(step=3)
        (snap,) = self.records("snapshot")
        self.assertEqual(snap["kv"]["cached"], 8)
        self.assertEqual(snap["kv"]["residual"], 0)


if __name__ == "__main__":
    unittest.main()
