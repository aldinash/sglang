"""Cache accounting (SGLANG_CACHE_ACCOUNTING_LOG): the reachable/orphaned census,
eviction attribution and match reason codes."""

import json
import os
import tempfile
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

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

    def __init__(self, parent, full_len, state=False, full_lock=0, state_lock=0):
        self.id = _Node._next_id
        _Node._next_id += 1
        self.children = {}
        self.last_access_time = float(self.id)
        full_value = list(range(full_len)) if full_len else None
        self.component_data = [
            _Cd(full_value, full_lock),
            _Cd(),
            _Cd([7] if state else None, state_lock),
        ]
        if parent is not None:
            parent.children[self.id] = self


class _StubTreeCore:
    def __init__(self):
        self.root_node = _Node(None, 0)
        self.root_node.component_data[FULL].value = []

    def slot_id(self, family):
        return {"token": FULL, "state": MAMBA}[family]

    def component_of(self, family):
        return SimpleNamespace(mamba_checkpoint_grid=64)


def _stub_accounting(path):
    tree_cache = SimpleNamespace(tree_core=_StubTreeCore(), page_size=1)
    return accounting.CacheAccounting(
        path=path, tree_cache=tree_cache, walkable=True, read_counter=lambda: 0.0
    )


def _records(path, rec_type):
    with open(path) as f:
        return [r for r in map(json.loads, f) if r["type"] == rec_type]


class _TmpLogMixin:
    def setUp(self):
        fd, self.path = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        self.addCleanup(os.remove, self.path)


class TestCensusStub(_TmpLogMixin, CustomTestCase):
    def test_state_below_makes_ancestors_reachable_only_along_full_kv(self):
        acct = _stub_accounting(self.path)
        root = acct.tree_core.root_node
        p = _Node(root, 4)  # no state, but X below has one
        x = _Node(p, 4, state=True)
        _Node(x, 8)  # leaf without state: orphaned
        _Node(p, 4, state=True, full_lock=1, state_lock=1)  # locked leaf state
        # A FULL tombstone (value None) above a state cuts the path for a hit.
        q = _Node(root, 0)
        _Node(q, 4, state=True)

        census = acct.tree_census()
        kv, states = census["kv"], census["states"]
        self.assertEqual(kv["tokens"], 24)
        self.assertEqual(kv["reachable"], 12)
        self.assertEqual(kv["orphaned"], 12)
        self.assertEqual(kv["locked"], 4)
        self.assertEqual(kv["reachable_locked"], 4)
        self.assertEqual(kv["leaf_tokens_without_state"], 8)
        self.assertEqual(states["nodes"], 3)
        self.assertEqual((states["leaf"], states["internal"]), (2, 1))
        self.assertEqual(states["unreachable"], 1)
        self.assertEqual(states["locked"], 1)

    def test_session_owner_is_unique_tag_in_subtree(self):
        acct = _stub_accounting(self.path)
        root = acct.tree_core.root_node
        shared = _Node(root, 4)
        a = _Node(shared, 6, state=True)
        b = _Node(shared, 2, state=True)
        for node, rid in ((a, "eval-1-s3-t0"), (b, "eval-1-s9-t2")):
            req = SimpleNamespace(rid=rid, last_node=node.id, origin_input_ids=[0])
            acct.on_checkpoint(req, up_to=10, is_finished=True)

        sessions = acct.tree_census()["sessions"]
        self.assertEqual(sessions["n_with_data"], 2)
        self.assertEqual(sessions["top"]["s3"]["tokens"], 6)
        self.assertEqual(sessions["top"]["s9"]["tokens"], 2)
        self.assertEqual(sessions["shared"]["tokens"], 4)


class TestEvictionStub(_TmpLogMixin, CustomTestCase):
    def test_leaf_state_counted_whichever_component_goes_first(self):
        """A FULL leaf evicted by the FULL walk frees FULL then its state; one
        evicted by the state walk frees the state first. Both had a state."""
        acct = _stub_accounting(self.path)
        root = acct.tree_core.root_node
        full_first = _Node(root, 8, state=True)
        state_first = _Node(root, 4, state=True)

        acct.evict_begin("evict", requested={"full_tokens": 12})
        acct.on_component_evict(full_first, FULL, 8)
        full_first.component_data[MAMBA].value = None
        acct.on_component_evict(full_first, MAMBA, 1)
        state_first.component_data[MAMBA].value = None
        acct.on_component_evict(state_first, MAMBA, 1)
        acct.on_component_evict(state_first, FULL, 4)
        acct.evict_end()

        (rec,) = _records(self.path, "evict")
        self.assertEqual(rec["full"]["tokens"], 12)
        self.assertEqual(rec["full"]["nodes_with_state"], 2)
        self.assertEqual(rec["full"]["tokens_without_state"], 0)
        self.assertEqual(rec["state"]["slots"], 2)
        self.assertEqual(rec["state"]["leaf_nodes"], 2)

    def test_empty_and_background_evictions_aggregate_per_interval(self):
        acct = _stub_accounting(self.path)
        node = _Node(acct.tree_core.root_node, 4, state=True)
        _Node(node, 4)
        for _ in range(3):
            acct.evict_begin("evict", requested={"full_tokens": 4})
            acct.evict_end()
        acct.evict_begin("path_trim", requested=None, emit=False)
        acct.on_component_evict(node, MAMBA, 1)
        acct.evict_end()
        self.assertEqual(_records(self.path, "evict"), [])

        acct._flush_background(now=0.0)
        recs = {r["reason"]: r for r in _records(self.path, "evict")}
        self.assertEqual(recs["evict_empty"]["calls"], 3)
        self.assertTrue(recs["evict_empty"]["aggregated"])
        self.assertEqual(recs["path_trim"]["state"]["internal_nodes"], 1)


class TestMatchReason(_TmpLogMixin, CustomTestCase):
    def test_reason_precedence(self):
        acct = _stub_accounting(self.path)  # grid 64
        cases = [
            (dict(usable=0, kv=0, expected=1000), "no_kv"),
            (dict(usable=100, kv=100, expected=1000), "prefix_not_in_tree"),
            (dict(usable=950, kv=999, expected=1000), "end_of_turn_grid"),
            (dict(usable=999, kv=999, expected=1000), "none"),
            (dict(usable=500, kv=999, expected=1000), "kv_without_state"),
            (dict(usable=950, kv=999, expected=None), "end_of_turn_grid"),
        ]
        for kwargs, reason in cases:
            with self.subTest(**kwargs):
                self.assertEqual(acct.classify(**kwargs), reason)

    def test_record_emitted_once_at_admission(self):
        acct = _stub_accounting(self.path)
        prev = SimpleNamespace(
            rid="eval-0-s4-t0", last_node=None, origin_input_ids=[0] * 700
        )
        acct.on_checkpoint(prev, up_to=900, is_finished=True)
        req = SimpleNamespace(rid="eval-0-s4-t1", is_retracted=False)
        result = SimpleNamespace(
            device_prefix_len=640,
            full_kv_hit_length=896,
            mamba_branching_seqlen=896,
            host_hit_length=0,
        )
        with patch.object(accounting, "ACCOUNTING", acct):
            acct.stash_match(req, result, input_len=1200)
            acct.on_admitted([req])
            acct.on_admitted([req])
        (rec,) = _records(self.path, "match")
        self.assertEqual((rec["session"], rec["turn"]), ("s4", 1))
        self.assertEqual(rec["gap"], 256)
        self.assertEqual(rec["uncached"], 560)
        self.assertEqual(rec["prefix_lost"], 0)
        self.assertEqual(rec["reason"], "kv_without_state")


class TestUnifiedRadixCacheAccounting(_TmpLogMixin, CustomTestCase):
    """The hooks inside the real UnifiedTreeCore / UnifiedRadixCache."""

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
        self.acct = accounting.CacheAccounting(
            path=self.path, tree_cache=self.cache, walkable=True
        )
        patcher = patch.object(accounting, "ACCOUNTING", self.acct)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _insert(self, tokens, with_state):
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

    def _node_id(self, tokens):
        from sglang.srt.mem_cache.radix_cache import RadixKey

        _, node_id, _ = self.cache.tree_core.match_full_device_prefix(
            RadixKey(array("q", tokens))
        )
        return node_id

    def test_state_tombstone_orphans_kv_and_evictions_are_attributed(self):
        from sglang.srt.mem_cache.base_prefix_cache import EvictParams

        # root -> P[1..4] -> X[5..8](state) -> L[9..16](no state)
        #                 -> Z[30..33](state)
        self._insert(list(range(1, 9)), with_state=True)
        self._insert(list(range(1, 17)), with_state=False)
        z_tokens = [1, 2, 3, 4, 30, 31, 32, 33]
        self._insert(z_tokens, with_state=True)

        kv = self.acct.tree_census()["kv"]
        self.assertEqual((kv["tokens"], kv["reachable"], kv["orphaned"]), (20, 12, 8))

        # Only X's state is unlocked, so the state walk tombstones X: P stays
        # reachable through Z, X joins L as orphaned.
        lock = self.cache.inc_lock_ref(self._node_id(z_tokens))
        self.cache.evict(EvictParams(mamba_num=1))
        census = self.acct.tree_census()
        self.assertEqual((census["kv"]["reachable"], census["kv"]["orphaned"]), (8, 12))
        self.assertEqual(census["states"]["nodes"], 1)
        state_evict = _records(self.path, "evict")[-1]
        self.assertEqual(state_evict["state"]["slots"], 1)
        self.assertEqual(state_evict["state"]["internal_nodes"], 1)
        self.assertEqual(state_evict["full"]["tokens"], 0)
        self.assertEqual(state_evict["result"]["state_slots"], 1)

        # The only unlocked FULL leaf is L, which never had a state.
        self.cache.evict(EvictParams(num_tokens=8))
        full_evict = _records(self.path, "evict")[-1]
        self.assertEqual(full_evict["full"]["tokens"], 8)
        self.assertEqual(full_evict["full"]["leaf_nodes"], 1)
        self.assertEqual(full_evict["full"]["nodes_with_state"], 0)
        self.assertEqual(full_evict["result"]["full_tokens"], 8)
        self.cache.dec_lock_ref(self._node_id(z_tokens), lock.to_dec_params())

    def test_snapshot_totals_close_over_the_pool(self):
        cache = self.cache
        self._insert(list(range(1, 9)), with_state=True)
        cap = self.allocator.size
        free = self.allocator.available_size()
        pool_stats = SimpleNamespace(
            full_capacity=cap,
            full_available_size=free,
            full_evictable_size=cache.full_evictable_size(),
            mamba_capacity=None,
        )
        obs = SimpleNamespace(
            get_pool_stats=lambda: pool_stats, session_held_tokens=lambda: 0
        )
        self.acct.maybe_snapshot(step=3, request_lists=dict, pool_stats_observer=obs)
        (snap,) = _records(self.path, "snapshot")
        self.assertEqual(snap["kv"]["residual"], 0)
        self.assertEqual(snap["tree"]["kv"]["tokens"], 8)
        self.assertEqual(
            snap["tree"]["kv"]["tokens"],
            snap["kv"]["cached_evictable"] + snap["kv"]["cached_locked"],
        )


if __name__ == "__main__":
    unittest.main()
