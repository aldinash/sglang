"""JSONL telemetry on what fills a UnifiedRadixCache and why requests recompute.

On when SGLANG_CACHE_ACCOUNTING_LOG=<path> is set (python tree core only):
  header    run config, once.
  snapshot  pools, tree census and top sessions per ..._ACCOUNTING_INTERVAL_S.
  evict     what one UnifiedRadixCache._evict call freed, by session.
  match     an admitted request's state-limited vs KV-only hit and its reason.

Cached KV is reachable when a device state sits at or below it on a path whose
FULL KV is intact, else orphaned. Sessions come from rids ``...-s<id>-t<turn>``.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections import defaultdict
from typing import TYPE_CHECKING, Callable, Iterable, Optional

from sglang.srt.environ import envs
from sglang.srt.managers.scheduler_components.pool_stats_observer import (
    SchedulerPoolStatsObserver,
    kv_mamba_slots,
    kv_private_tokens,
)
from sglang.srt.managers.scheduler_components.request_list import ListKind
from sglang.srt.mem_cache.kv.plan import TREE_STATE, TREE_TOKEN

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeNode
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

logger = logging.getLogger(__name__)

# The live instance; None when off. Hooks read it directly.
ACCOUNTING: Optional[CacheAccounting] = None

_RID_SESSION = re.compile(r"-s([^-]+)-t(\d+)$")
_SHARED = "shared"
_UNTAGGED = "untagged"
_TOP_SESSIONS = 20
_RUNNING_KINDS = (ListKind.DECODING, ListKind.PREFILL_LAUNCHED, ListKind.CHUNKED)
# Evictions outside an _evict call (by fold_victims kind), and _evict calls that
# freed nothing; reset by each snapshot.
_SINCE_LAST_KEYS = (
    "empty_evicts",
    "path_trim_full_tokens",
    "path_trim_state_slots",
    "other_full_tokens",
    "other_state_slots",
)


def parse_rid(rid: str) -> tuple[Optional[str], Optional[int]]:
    m = _RID_SESSION.search(rid)
    return (None, None) if m is None else ("s" + m[1], int(m[2]))


def match_reason(
    *, usable: int, kv: int, prev_prompt_len: Optional[int], grid: int
) -> str:
    """Why the usable prefix stops where it does; the first that applies wins."""
    if kv <= 0:
        return "no_kv"
    # The previous turn's prompt KV is gone (evicted, or never inserted).
    if prev_prompt_len is not None and kv + grid <= prev_prompt_len:
        return "prefix_not_in_tree"
    gap = kv - usable
    if gap <= 0:
        return "none"
    if gap < grid:
        return "end_of_turn_grid"
    return "kv_without_state"


class CacheAccounting:
    def __init__(
        self,
        *,
        path: str,
        tree_cache: UnifiedRadixCache,
        request_lists: Callable[[], dict],
        pool_stats_observer: SchedulerPoolStatsObserver,
        interval_s: float,
    ):
        self._file = open(path, "a", buffering=1)
        self._tree_cache = tree_cache
        self._tree_core = tree_core = tree_cache.tree_core
        self._request_lists = request_lists
        self._pool_stats_observer = pool_stats_observer
        self._interval_s = interval_s
        self._next_snapshot = 0.0
        self._full_ct = tree_core.slot_id(TREE_TOKEN)
        self._state_ct = tree_core.slot_id(TREE_STATE)
        self._grid = tree_core.component_of(TREE_STATE).mamba_checkpoint_grid
        # Node id -> session of the request whose checkpoint ended there.
        self._node_session: dict[int, str] = {}
        self._session_prompt_len: dict[str, int] = {}
        self._session_checkpoint_t: dict[str, float] = {}
        # Node id -> [session, had_state, full_tokens, state_slots] since the last fold.
        self._victims: dict[int, list] = {}
        self._evicted_since_last = dict.fromkeys(_SINCE_LAST_KEYS, 0)
        self._write(
            {
                "type": "header",
                "v": 2,
                "t": round(time.time(), 3),
                "interval_s": interval_s,
                "page_size": tree_cache.page_size,
                "state_grid": self._grid,
            }
        )

    def _write(self, rec: dict) -> None:
        self._file.write(json.dumps(rec, separators=(",", ":")) + "\n")

    def on_checkpoint(self, req: Req, *, is_finished: bool) -> None:
        session, _ = parse_rid(req.rid)
        if session is None:
            return
        if req.last_node is not None:
            self._node_session[req.last_node] = session
        self._session_checkpoint_t[session] = time.time()
        if is_finished:
            self._session_prompt_len[session] = len(req.origin_input_ids)

    def on_admitted(self, reqs: Iterable[Req]) -> None:
        now = round(time.time(), 3)
        for req in reqs:
            session, turn = parse_rid(req.rid)
            prev = self._session_prompt_len.get(session)
            usable, kv = req.prefix_len, req.full_kv_hit_length
            reason = match_reason(
                usable=usable, kv=kv, prev_prompt_len=prev, grid=self._grid
            )
            self._write(
                {
                    "type": "match",
                    "t": now,
                    "rid": req.rid,
                    "session": session,
                    "turn": turn,
                    "input_len": len(req.full_untruncated_fill_ids),
                    "usable_len": usable,
                    "kv_len": kv,
                    "host_hit_len": req.host_hit_length,
                    "prev_prompt_len": prev,
                    "retracted": req.is_retracted,
                    "reason": reason,
                }
            )

    def on_component_evict(
        self, node: UnifiedTreeNode, component_type: ComponentType, freed: int
    ) -> None:
        if freed <= 0:
            return
        victim = self._victims.get(node.id)
        if victim is None:
            st = self._state_ct
            had_state = (
                component_type == st or node.component_data[st].value is not None
            )
            victim = [self._session_of(node), had_state, 0, 0]
            self._victims[node.id] = victim
        if component_type == self._full_ct:
            victim[2] += freed
        elif component_type == self._state_ct:
            victim[3] += freed

    def fold_victims(self, kind: str) -> None:
        """Move pending victims into the snapshot counters of ``kind``."""
        counters = self._evicted_since_last
        for _, _, tokens, slots in self._victims.values():
            counters[f"{kind}_full_tokens"] += tokens
            counters[f"{kind}_state_slots"] += slots
        self._victims.clear()

    def on_evict(self) -> None:
        """Write one record for the victims of the _evict call that just ended."""
        victims = self._victims.values()
        if not victims:
            self._evicted_since_last["empty_evicts"] += 1
            return
        now = time.time()
        full_tokens = full_tokens_with_state = state_slots = 0
        sessions = defaultdict(lambda: [0, 0])
        for session, had_state, tokens, slots in victims:
            full_tokens += tokens
            full_tokens_with_state += tokens if had_state else 0
            state_slots += slots
            sessions[session][0] += tokens
            sessions[session][1] += slots
        top = sorted(sessions.items(), key=lambda item: (-item[1][0], -item[1][1]))
        self._write(
            {
                "type": "evict",
                "t": round(now, 3),
                "nodes": len(victims),
                "full_tokens": full_tokens,
                "full_tokens_with_state": full_tokens_with_state,
                "state_slots": state_slots,
                "sessions": {
                    s: {
                        "full_tokens": t,
                        "state_slots": n,
                        "idle_s": self._idle_s(s, now),
                    }
                    for s, (t, n) in top[:_TOP_SESSIONS]
                },
            }
        )
        self._victims.clear()

    def _idle_s(self, session: str, now: float) -> Optional[float]:
        """Seconds since the session last checkpointed anywhere in the tree."""
        t = self._session_checkpoint_t.get(session)
        return None if t is None else round(now - t, 2)

    def _session_of(self, node: UnifiedTreeNode) -> str:
        """The node's tag, else the unique tag in its first 32 descendants."""
        tags = self._node_session
        found = tags.get(node.id)
        queue = [] if found is not None else list(node.children.values())
        # Arbitrary bound; keeps attributing a victim cheap.
        for _ in range(32):
            if not queue:
                break
            n = queue.pop()
            s = tags.get(n.id)
            if s is None:
                queue.extend(n.children.values())
            elif found is None:
                found = s
            elif s != found:
                return _SHARED
        return found or _UNTAGGED

    def maybe_snapshot(self, *, step: int) -> None:
        global ACCOUNTING
        now = time.time()
        if now < self._next_snapshot:
            return
        self._next_snapshot = now + self._interval_s
        try:
            self._write(self._snapshot(now=now, step=step))
        except Exception:
            logger.exception("Cache accounting snapshot failed; disabling it")
            ACCOUNTING = None

    def _snapshot(self, *, now: float, step: int) -> dict:
        t0 = time.perf_counter()
        self.fold_victims("other")
        kv, state, sessions = self._census()
        obs = self._pool_stats_observer
        pool = obs.get_pool_stats()
        lists = self._request_lists()
        session_kvs = {id(skv) for skv in self._tree_cache.session_records().values()}
        req_kvs = [
            req.kv
            for reqs in lists.values()
            for req in reqs
            if id(req.kv) not in session_kvs
        ]
        page_size = self._tree_cache.page_size
        kv = {
            "total": pool.full_capacity,
            "free": pool.full_available_size,
            "requests": sum(
                kv_private_tokens(rkv, page_size) for rkv in req_kvs if rkv.holds_kv
            ),
            "session_held": obs.session_held_tokens(),
            **kv,
        }
        # Nonzero when the census and the pool counters disagree.
        kv["residual"] = kv["total"] - (
            kv["free"] + kv["requests"] + kv["session_held"] + kv["cached"]
        )
        rec = {
            "type": "snapshot",
            "t": round(now, 3),
            "step": step,
            "running": sum(len(lists.get(k, ())) for k in _RUNNING_KINDS),
            "queued": len(lists.get(ListKind.WAITING, ())),
            "kv": kv,
        }
        if pool.mamba_capacity is not None:
            rec["state"] = {
                "total": pool.mamba_capacity,
                "free": pool.mamba_available_size,
                "requests": sum(kv_mamba_slots(rkv) for rkv in req_kvs),
                "session_held": obs.session_held_mamba_slots(),
                **state,
            }
        rec["sessions"] = sessions
        rec["evicted_since_last"] = self._evicted_since_last
        self._evicted_since_last = dict.fromkeys(_SINCE_LAST_KEYS, 0)
        rec["walk_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return rec

    def _census(self) -> tuple[dict, dict, dict]:
        """One tree walk: KV and state totals, reachable vs orphaned, per session."""
        full_ct, state_ct = self._full_ct, self._state_ct
        order = []
        stack = [(c, True) for c in self._tree_core.root_node.children.values()]
        while stack:
            node, path_ok = stack.pop()
            path_ok = path_ok and node.component_data[full_ct].value is not None
            order.append((node, path_ok))
            stack.extend((c, path_ok) for c in node.children.values())

        kv = dict.fromkeys(
            ("cached", "locked", "reachable", "orphaned", "orphaned_locked"), 0
        )
        state = dict.fromkeys(("cached", "locked", "internal", "unreachable"), 0)
        per_session = defaultdict(lambda: [0, 0, 0])  # tokens, orphaned, state slots
        state_below: dict[int, bool] = {}
        owner: dict[int, str] = {}
        for node, path_ok in reversed(order):
            full, st = node.component_data[full_ct], node.component_data[state_ct]
            children = node.children.values()
            tokens = 0 if full.value is None else len(full.value)
            slots = 0 if st.value is None else len(st.value)
            state_below[node.id] = full.value is not None and (
                slots > 0 or any(state_below[c.id] for c in children)
            )
            # The node's tag, else the one session tagged below; several = shared.
            own = self._node_session.get(node.id)
            for child_owner in {owner[c.id] for c in children} - {own, _UNTAGGED}:
                own = child_owner if own is None else _SHARED
            owner[node.id] = own = own or _UNTAGGED

            locked = full.lock_ref > 0
            reachable = path_ok and state_below[node.id]
            kv["cached"] += tokens
            kv["locked"] += tokens if locked else 0
            kv["reachable" if reachable else "orphaned"] += tokens
            kv["orphaned_locked"] += tokens if locked and not reachable else 0
            if tokens or slots:
                usage = per_session[own]
                usage[0] += tokens
                usage[1] += 0 if reachable else tokens
                usage[2] += slots
            if slots:
                state["cached"] += slots
                state["locked"] += slots if st.lock_ref > 0 else 0
                state["internal"] += slots if children else 0
                state["unreachable"] += 0 if path_ok else slots

        self._node_session = {k: v for k, v in self._node_session.items() if k in owner}
        kv["evictable"] = kv["cached"] - kv["locked"]
        top = sorted(per_session.items(), key=lambda item: -item[1][0])
        sessions = {
            "n": sum(1 for s in per_session if s not in (_SHARED, _UNTAGGED)),
            "top": {
                s: {"kv": v[0], "orphaned": v[1], "states": v[2]}
                for s, v in top[:_TOP_SESSIONS]
            },
        }
        return kv, state, sessions


def start(
    *,
    tree_cache: BasePrefixCache,
    request_lists: Callable[[], dict],
    pool_stats_observer: SchedulerPoolStatsObserver,
) -> None:
    """Install ACCOUNTING when SGLANG_CACHE_ACCOUNTING_LOG is set."""
    global ACCOUNTING
    path = envs.SGLANG_CACHE_ACCOUNTING_LOG.get()
    if not path:
        return
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    if not (
        isinstance(tree_cache, UnifiedRadixCache)
        and isinstance(tree_cache.tree_core, UnifiedTreeCore)
        and tree_cache.tree_core.slot_id(TREE_STATE) is not None
    ):
        logger.warning(
            "SGLANG_CACHE_ACCOUNTING_LOG needs a UnifiedRadixCache with a state "
            "component and SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python; ignored"
        )
        return
    ACCOUNTING = CacheAccounting(
        path=path,
        tree_cache=tree_cache,
        request_lists=request_lists,
        pool_stats_observer=pool_stats_observer,
        interval_s=envs.SGLANG_CACHE_ACCOUNTING_INTERVAL_S.get(),
    )
    logger.info("Cache accounting: writing %s", path)
