"""Cache accounting: JSON-lines telemetry on what fills the KV and state pools of
a UnifiedRadixCache, and why evictions and recomputes happen.

Off unless ``SGLANG_CACHE_ACCOUNTING_LOG=<path>`` is set. When off, every hook
is one module-global ``None`` check (``ACCOUNTING``): no walks, no allocations.

Records (one JSON object per line, ``type`` field):

- ``header``   once at start: config of the run.
- ``snapshot`` at most once per ``SGLANG_CACHE_ACCOUNTING_INTERVAL_S`` (default
  1.0 s) from the scheduler loop: pool totals, a tree census (cached KV split
  into reachable / orphaned w.r.t. device states), state slots and per-session
  footprint.
- ``evict``    one per ``UnifiedRadixCache._evict`` call (``reason="evict"``),
  plus per-interval aggregates for evictions outside it (``reason="path_trim"``
  for ``_evict_excess_path_states``, ``"evict_empty"`` for ``_evict`` calls that
  freed nothing, ``"other"`` for anything else; ``aggregated: true``).
- ``match``    one per request admitted from the waiting queue, from the match
  the admission pass ran. ``kv_len`` is the FULL-KV hit ignoring states
  (``MatchResult.full_kv_hit_length``), ``usable_len`` the state-limited hit.
  ``reason``, first that applies (grid = the state checkpoint grid, 256 if
  unknown; prev = the prompt length of the session's last finished turn):
  ``no_kv`` kv_len == 0; ``prefix_not_in_tree`` kv_len + grid <= prev (the
  previous turn's prompt KV is not in the tree: evicted, or never inserted);
  ``none`` no gap; ``end_of_turn_grid`` gap < grid with KV reaching the
  previous turn end; ``kv_without_state`` otherwise (KV present, no state
  deep enough).

"Reachable": a cached FULL token whose node has, at or below it on some path, a
node holding a device state, with FULL KV present on every node of the path
from the root down to that state. A future match can use it. "Orphaned": the
rest; such KV can never be a hit until a state is published below it.

Sessions come from rids ``...-s<session>-t<turn>``; nodes are tagged with the
session of the request whose checkpoint ended on them, and a node's session
is the unique session tagged in its subtree ("shared" if several).

This module imports nothing from sglang at module level so the scheduler, the
tree core and the cache can import it without cycles.
"""

from __future__ import annotations

import atexit
import bisect
import json
import logging
import os
import re
import sys
import time
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

# The live instance, or None when accounting is off. Hooks read it directly.
ACCOUNTING: Optional[CacheAccounting] = None

SCHEMA_VERSION = 1
_SHARED = "shared"
_UNTAGGED = "untagged"
_RID_RE = re.compile(r"-s(?P<session>[^-]+)-t(?P<turn>\d+)$")
_DEFAULT_GRID = 256
_TOP_N_SESSIONS = 20
_TOP_N_EVICT_SESSIONS = 10
_MAX_PENDING_MATCHES = 20000
# Frames of these files are skipped when naming an eviction's caller.
_CALLER_SKIP = ("/mem_cache/", "rank_consensus", "contextlib", "functools")


def parse_rid(rid: Any) -> tuple[Optional[str], Optional[int]]:
    """``eval-<ns>-s<session>-t<turn>`` -> (``"s<session>"``, turn)."""
    if not isinstance(rid, str):
        return None, None
    m = _RID_RE.search(rid)
    if m is None:
        return None, None
    return "s" + m.group("session"), int(m.group("turn"))


def _stdout_dir() -> str:
    """The directory of the file stdout goes to (a run's server.log), else cwd."""
    try:
        target = os.readlink("/proc/self/fd/1")
        if target.startswith("/") and os.path.isfile(target):
            return os.path.dirname(target)
    except OSError:
        pass
    return os.getcwd()


def resolve_log_path(path: str) -> str:
    """Expand ``$VARS``, ``~`` and ``{stdout_dir}`` / ``{pid}`` placeholders."""
    path = os.path.expanduser(os.path.expandvars(path))
    if "{stdout_dir}" in path:
        path = path.replace("{stdout_dir}", _stdout_dir())
    return path.replace("{pid}", str(os.getpid()))


def _default_counter_reader() -> Callable[[], float]:
    from sglang.srt.mem_cache.unified_cache.components import base

    return lambda: base._LAST_ACCESS_TIME_COUNTER_FLOAT


class _CounterClock:
    """Maps the tree's logical ``last_access_time`` counter to wall time by
    sampling (counter, time) pairs; ages are accurate to the sampling period."""

    def __init__(
        self,
        read_counter: Callable[[], float],
        min_period_s: float = 0.05,
        max_samples: int = 200_000,
    ):
        self._read = read_counter
        self._period = min_period_s
        self._max = max_samples
        self._c: list[float] = []
        self._t: list[float] = []

    def sample(self, now: float, force: bool = False) -> None:
        if not force and self._t and now - self._t[-1] < self._period:
            return
        c = self._read()
        if self._c and c <= self._c[-1]:
            return
        self._c.append(c)
        self._t.append(now)
        if len(self._c) > self._max:
            half = self._max // 2
            del self._c[:half], self._t[:half]

    def age_s(self, counter: float, now: float) -> Optional[float]:
        """Seconds since the counter read ``counter`` (a lower bound when it
        predates the first sample)."""
        cs = self._c
        if not cs:
            return None
        i = bisect.bisect_left(cs, counter)
        if i == 0:
            t = self._t[0]
        elif i == len(cs):
            t = self._t[-1]
        else:
            c0, c1 = cs[i - 1], cs[i]
            t0, t1 = self._t[i - 1], self._t[i]
            t = t0 + (t1 - t0) * (counter - c0) / (c1 - c0)
        return max(0.0, now - t)


class _EvictAcc:
    """Victims of one eviction call (or one interval's background evictions)."""

    __slots__ = ("reason", "requested", "caller", "calls", "t0", "nodes", "emit")

    def __init__(self, reason, requested, caller, emit):
        self.reason = reason
        self.requested = requested
        self.caller = caller
        self.emit = emit
        self.calls = 1
        self.t0 = time.perf_counter()
        # node id -> [is_leaf, had_device_state, last_access_time, session,
        #             full_tokens_freed, state_slots_freed]
        self.nodes: dict[int, list] = {}

    def merge(self, other: _EvictAcc) -> None:
        self.calls += other.calls
        for nid, rec in other.nodes.items():
            mine = self.nodes.get(nid)
            if mine is None:
                self.nodes[nid] = rec
            else:
                mine[4] += rec[4]
                mine[5] += rec[5]


def _age_stats(ages: list[float]) -> Optional[dict]:
    if not ages:
        return None
    ages.sort()
    return {
        "min": round(ages[0], 2),
        "p50": round(ages[len(ages) // 2], 2),
        "max": round(ages[-1], 2),
    }


class CacheAccounting:
    def __init__(
        self,
        *,
        path: str,
        tree_cache: Any,
        walkable: bool,
        interval_s: float = 1.0,
        read_counter: Optional[Callable[[], float]] = None,
        top_n: int = _TOP_N_SESSIONS,
    ):
        self.path = path
        self.interval_s = max(0.0, float(interval_s))
        self.top_n = top_n
        self.step = 0
        self._file = open(path, "a", buffering=1)
        self._clock = _CounterClock(read_counter or _default_counter_reader())
        self._next_snapshot = 0.0
        self._stack: list[_EvictAcc] = []
        self._bg: dict[str, _EvictAcc] = {}
        self._node_session: dict[int, str] = {}
        # session -> (prompt length, prompt+output length) of its last finished turn
        self._session_last: dict[str, tuple[int, int]] = {}
        self._pending_match: dict[str, tuple] = {}
        self._errors = 0
        self.tree_cache = tree_cache
        self.tree_core = tc = tree_cache.tree_core
        # The census and eviction hooks read Python tree nodes.
        self.walkable = walkable
        self.full_ct = tc.slot_id("token") if walkable else None
        self.state_ct = tc.slot_id("state") if walkable else None
        self.grid = (
            tc.component_of("state").mamba_checkpoint_grid
            if self.state_ct is not None
            else _DEFAULT_GRID
        )

    def close(self) -> None:
        try:
            self._file.close()
        except Exception:
            pass

    def _write(self, rec: dict) -> None:
        self._file.write(json.dumps(rec, separators=(",", ":"), default=str) + "\n")

    def _report_error(self, where: str) -> None:
        self._errors += 1
        if self._errors <= 5:
            logger.exception("cache accounting: %s failed (disabled after 50)", where)
        if self._errors >= 50:
            global ACCOUNTING
            ACCOUNTING = None
            logger.error("cache accounting disabled after repeated errors")

    def write_header(self, extra: Optional[dict] = None) -> None:
        rec = {
            "type": "header",
            "v": SCHEMA_VERSION,
            "t": round(time.time(), 3),
            "pid": os.getpid(),
            "interval_s": self.interval_s,
            "tree_core": type(self.tree_core).__name__,
            "walkable": self.walkable,
            "full_slot": None if self.full_ct is None else int(self.full_ct),
            "state_slot": None if self.state_ct is None else int(self.state_ct),
            "state_grid": self.grid,
            "page_size": self.tree_cache.page_size,
        }
        if extra:
            rec.update(extra)
        self._write(rec)

    # ---- node -> session ----

    def _session_of_node(self, node) -> Optional[str]:
        tags = self._node_session
        sid = tags.get(node.id)
        if sid is not None:
            return sid
        found = None
        queue = list(node.children.values())
        seen = 0
        while queue and seen < 32:
            n = queue.pop()
            seen += 1
            s = tags.get(n.id)
            if s is not None:
                if found is None:
                    found = s
                elif s != found:
                    return _SHARED
                continue
            queue.extend(n.children.values())
        return found

    # ---- hooks: checkpoint / match / admission ----

    def on_checkpoint(self, req, *, up_to: int, is_finished: bool) -> None:
        session, _ = parse_rid(req.rid)
        if session is None:
            return
        node_id = req.last_node
        if isinstance(node_id, int):
            self._node_session[node_id] = session
        if is_finished:
            self._session_last[session] = (len(req.origin_input_ids), int(up_to))

    def stash_match(self, req, result, *, input_len: int) -> None:
        pending = self._pending_match
        rid = req.rid
        pending.pop(rid, None)
        pending[rid] = (
            time.time(),
            int(input_len),
            int(result.device_prefix_len),
            int(result.full_kv_hit_length),
            result.mamba_branching_seqlen,
            int(result.host_hit_length),
        )
        if len(pending) > _MAX_PENDING_MATCHES:
            for key in list(pending)[: _MAX_PENDING_MATCHES // 2]:
                del pending[key]

    def classify(self, *, usable: int, kv: int, expected: Optional[int]) -> str:
        """Why the usable prefix stops where it does; see the module docstring."""
        grid = self.grid
        if kv <= 0:
            return "no_kv"
        if expected is not None and kv + grid <= expected:
            return "prefix_not_in_tree"
        gap = kv - usable
        if gap <= 0:
            return "none"
        if gap < grid and (expected is None or kv + grid > expected):
            return "end_of_turn_grid"
        return "kv_without_state"

    def on_admitted(self, reqs) -> None:
        if ACCOUNTING is not self:
            return
        try:
            now = time.time()
            for req in reqs:
                m = self._pending_match.pop(req.rid, None)
                if m is None:
                    continue
                t_match, input_len, usable, kv, branching, host_hit = m
                session, turn = parse_rid(req.rid)
                prev = self._session_last.get(session) if session else None
                prev_prompt, prev_total = prev if prev else (None, None)
                rec = {
                    "type": "match",
                    "t": round(now, 3),
                    "step": self.step,
                    "rid": req.rid,
                    "session": session,
                    "turn": turn,
                    "input_len": input_len,
                    "usable_len": usable,
                    "kv_len": kv,
                    "gap": max(0, kv - usable),
                    "uncached": input_len - usable,
                    "host_hit": host_hit,
                    "mamba_branching_seqlen": branching,
                    "prev_prompt_len": prev_prompt,
                    "prev_total_len": prev_total,
                    "prefix_lost": (
                        None if prev_prompt is None else max(0, prev_prompt - kv)
                    ),
                    "reason": self.classify(usable=usable, kv=kv, expected=prev_prompt),
                    "retracted": req.is_retracted,
                    "wait_ms": round((now - t_match) * 1000, 1),
                }
                self._write(rec)
        except Exception:
            self._report_error("match record")

    # ---- hooks: eviction ----

    def _caller(self) -> list[str]:
        out = []
        f = sys._getframe(2)
        while f is not None and len(out) < 3:
            fn = f.f_code.co_filename
            if not any(s in fn for s in _CALLER_SKIP):
                out.append(f"{os.path.basename(fn)}:{f.f_code.co_name}")
            f = f.f_back
        return out

    def evict_begin(self, reason: str, requested: Optional[dict], emit: bool = True):
        self._clock.sample(time.time(), force=True)
        caller = self._caller() if emit else None
        self._stack.append(_EvictAcc(reason, requested, caller, emit))

    def evict_end(self, result=None) -> None:
        acc = self._stack.pop()
        try:
            if acc.emit and acc.nodes:
                self._write(self._evict_record(acc, time.time(), result))
            else:
                if acc.emit:
                    # Calls that freed nothing (all locked) are counted per interval.
                    acc.reason = "evict_empty"
                bg = self._bg.get(acc.reason)
                if bg is None:
                    self._bg[acc.reason] = acc
                else:
                    bg.merge(acc)
        except Exception:
            self._report_error("evict record")

    def on_component_evict(self, node, component_type, device_freed: int) -> None:
        """Called by the tree core after a component's data left ``node``."""
        if device_freed <= 0:
            return
        if self._stack:
            acc = self._stack[-1]
        else:
            acc = self._bg.get("other")
            if acc is None:
                acc = self._bg["other"] = _EvictAcc("other", None, None, False)
                acc.calls = 0
        rec = acc.nodes.get(node.id)
        if rec is None:
            st = self.state_ct
            had_state = component_type == st or (
                st is not None and node.component_data[st].value is not None
            )
            rec = [
                not node.children,
                had_state,
                node.last_access_time,
                self._session_of_node(node),
                0,
                0,
            ]
            acc.nodes[node.id] = rec
        if component_type == self.full_ct:
            rec[4] += device_freed
        elif component_type == self.state_ct:
            rec[5] += device_freed

    def _evict_record(
        self, acc: _EvictAcc, now: float, result=None, aggregated: bool = False
    ) -> dict:
        clock = self._clock
        full = {"tokens": 0, "nodes": 0, "leaf_nodes": 0, "nodes_with_state": 0}
        full["tokens_with_state"] = 0
        state = {"slots": 0, "nodes": 0, "leaf_nodes": 0, "internal_nodes": 0}
        full_ages, state_ages = [], []
        sessions: dict[str, list[int]] = {}
        for is_leaf, had_state, last_access, session, ftok, slots in acc.nodes.values():
            age = clock.age_s(last_access, now)
            if ftok:
                full["tokens"] += ftok
                full["nodes"] += 1
                full["leaf_nodes"] += is_leaf
                if had_state:
                    full["nodes_with_state"] += 1
                    full["tokens_with_state"] += ftok
                if age is not None:
                    full_ages.append(age)
            if slots:
                state["slots"] += slots
                state["nodes"] += 1
                if is_leaf:
                    state["leaf_nodes"] += 1
                else:
                    state["internal_nodes"] += 1
                if age is not None:
                    state_ages.append(age)
            s = sessions.setdefault(session or _UNTAGGED, [0, 0])
            s[0] += ftok
            s[1] += slots
        full["tokens_without_state"] = full["tokens"] - full["tokens_with_state"]
        full["age_s"] = _age_stats(full_ages)
        state["age_s"] = _age_stats(state_ages)
        top = sorted(sessions.items(), key=lambda kv: (-kv[1][0], -kv[1][1]))
        rec = {
            "type": "evict",
            "t": round(now, 3),
            "step": self.step,
            "reason": acc.reason,
            "calls": acc.calls,
            "aggregated": aggregated,
            "requested": acc.requested,
            "dur_ms": (
                None if aggregated else round((time.perf_counter() - acc.t0) * 1000, 3)
            ),
            "full": full,
            "state": state,
            "n_sessions": sum(1 for k in sessions if k not in (_SHARED, _UNTAGGED)),
            "sessions": {
                k: {"full_tokens": v[0], "state_slots": v[1]}
                for k, v in top[:_TOP_N_EVICT_SESSIONS]
            },
        }
        if acc.caller:
            rec["caller"] = acc.caller
        if result is not None:
            rec["result"] = {
                "full_tokens": result.num_tokens_evicted,
                "state_slots": result.mamba_num_evicted,
            }
        return rec

    def _flush_background(self, now: float) -> None:
        bg, self._bg = self._bg, {}
        for acc in bg.values():
            if acc.nodes or acc.reason == "evict_empty":
                self._write(self._evict_record(acc, now, aggregated=True))

    # ---- tree census ----

    def tree_census(self) -> dict:
        """One walk of the tree: cached KV and states, reachable vs orphaned,
        per session."""
        tc = self.tree_core
        full_ct, st = self.full_ct, self.state_ct
        tags = self._node_session
        order: list = []
        stack = [(c, True) for c in tc.root_node.children.values()]
        while stack:
            node, ok = stack.pop()
            ok = ok and node.component_data[full_ct].value is not None
            order.append((node, ok))
            if node.children:
                stack.extend((c, ok) for c in node.children.values())

        kv = dict.fromkeys(
            (
                "tokens",
                "locked",
                "reachable",
                "reachable_locked",
                "orphaned",
                "orphaned_locked",
                "nodes",
                "leaves",
                "leaf_tokens",
                "leaves_with_state",
                "leaf_tokens_without_state",
            ),
            0,
        )
        states = dict.fromkeys(
            ("nodes", "slots", "leaf", "internal", "locked", "unreachable"), 0
        )
        sess: dict[str, list[int]] = {}  # tokens, reachable, orphaned, states
        reach_below: dict[int, bool] = {}
        owner: dict[int, Optional[str]] = {}
        for node, path_ok in reversed(order):
            cds = node.component_data
            fcd = cds[full_ct]
            fv = fcd.value
            children = node.children
            ntok = len(fv) if fv is not None else 0
            nslots = 0
            if st is not None:
                mv = cds[st].value
                if mv is not None:
                    nslots = len(mv)
            rb = fv is not None and (
                nslots > 0 or any(reach_below[c.id] for c in children.values())
            )
            reach_below[node.id] = rb
            own = tags.get(node.id)
            for c in children.values():
                co = owner[c.id]
                if co is None or co == own:
                    continue
                if own is None:
                    own = co
                else:
                    own = _SHARED
                    break
            owner[node.id] = own
            locked = fcd.lock_ref > 0
            reachable = path_ok and rb
            kv["nodes"] += 1
            kv["tokens"] += ntok
            if locked:
                kv["locked"] += ntok
            if reachable:
                kv["reachable"] += ntok
                if locked:
                    kv["reachable_locked"] += ntok
            else:
                kv["orphaned"] += ntok
                if locked:
                    kv["orphaned_locked"] += ntok
            if not children:
                kv["leaves"] += 1
                kv["leaf_tokens"] += ntok
                if nslots:
                    kv["leaves_with_state"] += 1
                else:
                    kv["leaf_tokens_without_state"] += ntok
            if nslots:
                states["nodes"] += 1
                states["slots"] += nslots
                states["leaf" if not children else "internal"] += 1
                if cds[st].lock_ref > 0:
                    states["locked"] += 1
                if not path_ok:
                    states["unreachable"] += 1
            s = sess.get(own or _UNTAGGED)
            if s is None:
                s = sess[own or _UNTAGGED] = [0, 0, 0, 0]
            s[0] += ntok
            s[1 if reachable else 2] += ntok
            s[3] += nslots > 0

        live = owner.keys()
        self._node_session = {k: v for k, v in tags.items() if k in live}
        kv["evictable"] = kv["tokens"] - kv["locked"]
        named = [(k, v) for k, v in sess.items() if k not in (_SHARED, _UNTAGGED)]
        named.sort(key=lambda kv_: -kv_[1][0])

        def fmt(v):
            return {"tokens": v[0], "reachable": v[1], "orphaned": v[2], "states": v[3]}

        sessions = {
            "n_with_data": sum(1 for _, v in named if v[0] or v[3]),
            "top": {k: fmt(v) for k, v in named[: self.top_n]},
        }
        for k in (_SHARED, _UNTAGGED):
            if k in sess:
                sessions[k] = fmt(sess[k])
        return {"kv": kv, "states": states, "sessions": sessions}

    # ---- periodic snapshot ----

    def maybe_snapshot(
        self,
        *,
        step: int,
        request_lists: Callable[[], dict],
        pool_stats_observer: Any,
    ) -> None:
        """Called every scheduler iteration; writes a snapshot once per interval."""
        if ACCOUNTING is not self:
            return
        now = time.time()
        self._clock.sample(now)
        if now < self._next_snapshot:
            return
        self._next_snapshot = now + self.interval_s
        try:
            self._snapshot(
                now=now,
                step=step,
                lists=request_lists(),
                obs=pool_stats_observer,
            )
        except Exception:
            self._report_error("snapshot")

    def _request_footprint(self, lists: dict) -> dict:
        from sglang.srt.managers.scheduler_components.pool_stats_observer import (
            kv_mamba_slots,
            kv_private_tokens,
        )
        from sglang.srt.managers.scheduler_components.request_list import ListKind

        counts = {kind.name.lower(): len(reqs) for kind, reqs in lists.items()}
        running = sum(
            len(lists.get(k, ()))
            for k in (ListKind.DECODING, ListKind.PREFILL_LAUNCHED, ListKind.CHUNKED)
        )
        queued = sum(
            len(lists.get(k, ())) for k in (ListKind.WAITING, ListKind.GRAMMAR)
        )
        page_size = self.tree_cache.page_size
        session_kvs = {id(kv) for kv in self.tree_cache.session_records().values()}
        private_tokens = private_slots = owners = 0
        seen: set[int] = set()
        for reqs in lists.values():
            for req in reqs:
                if id(req) in seen:
                    continue
                seen.add(id(req))
                kv = req.kv
                if id(kv) in session_kvs:
                    continue
                if kv.holds_kv:
                    owners += 1
                    private_tokens += kv_private_tokens(kv, page_size)
                private_slots += kv_mamba_slots(kv)
        return {
            "running": running,
            "queued": queued,
            "lists": {k: v for k, v in counts.items() if v},
            "owners": owners,
            "private_tokens": private_tokens,
            "private_state_slots": private_slots,
        }

    def _snapshot(self, *, now: float, step: int, lists: dict, obs: Any) -> None:
        t0 = time.perf_counter()
        self.step = step
        self._flush_background(now)
        cache = self.tree_cache
        ps = obs.get_pool_stats()
        reqs = self._request_footprint(lists)

        kv_total = ps.full_capacity
        kv_free = ps.full_available_size
        kv_evictable = ps.full_evictable_size
        kv_protected = cache.full_protected_size()
        kv_session = obs.session_held_tokens()
        kv = {
            "total": kv_total,
            "free": kv_free,
            "running_private": reqs["private_tokens"],
            "session_held": kv_session,
            "cached_evictable": kv_evictable,
            "cached_locked": kv_protected,
        }
        kv["residual"] = kv_total - (
            kv_free + reqs["private_tokens"] + kv_session + kv_evictable + kv_protected
        )
        rec = {
            "type": "snapshot",
            "t": round(now, 3),
            "step": self.step,
            "running": reqs["running"],
            "queued": reqs["queued"],
            "lists": reqs["lists"],
            "kv": kv,
        }
        if ps.mamba_capacity is not None:
            st_evictable = ps.mamba_evictable_size or 0
            st_protected = cache.mamba_protected_size()
            st_session = obs.session_held_mamba_slots()
            state = {
                "total": ps.mamba_capacity,
                "free": ps.mamba_available_size,
                "running": reqs["private_state_slots"],
                "session_held": st_session,
                "cached_evictable": st_evictable,
                "cached_locked": st_protected,
            }
            state["residual"] = ps.mamba_capacity - (
                ps.mamba_available_size
                + reqs["private_state_slots"]
                + st_session
                + st_evictable
                + st_protected
            )
            ckpt = cache.token_to_kv_pool_allocator.state.ckpt_pool
            if ckpt is not None:
                # int8 checkpoints: tree states live in their own pool.
                state["ckpt_pool"] = {
                    "free": ckpt.available_size(),
                    "cached_evictable": cache.mamba_evictable_size(),
                    "cached_locked": st_protected,
                }
            rec["state"] = state
        if self.walkable:
            census = self.tree_census()
            census["kv"]["counter_evictable"] = cache.full_evictable_size()
            census["kv"]["counter_locked"] = kv_protected
            rec["tree"] = census
        rec["walk_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        self._write(rec)


def init_from_env(tree_cache, extra_header: Optional[dict] = None):
    """Create the instance from SGLANG_CACHE_ACCOUNTING_LOG, or return None."""
    global ACCOUNTING
    from sglang.srt.environ import envs
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    raw = envs.SGLANG_CACHE_ACCOUNTING_LOG.get()
    if not raw:
        return None
    if not isinstance(tree_cache, UnifiedRadixCache):
        logger.warning(
            "cache accounting: needs a UnifiedRadixCache, got %s; off",
            type(tree_cache).__name__,
        )
        return None
    path = resolve_log_path(raw)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    acct = CacheAccounting(
        path=path,
        tree_cache=tree_cache,
        interval_s=envs.SGLANG_CACHE_ACCOUNTING_INTERVAL_S.get(),
        walkable=isinstance(tree_cache.tree_core, UnifiedTreeCore),
    )
    acct.write_header(extra_header)
    if not acct.walkable:
        logger.warning(
            "cache accounting: tree core %s is not walkable; tree census and "
            "eviction events are off (set SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python)",
            type(acct.tree_core).__name__,
        )
    atexit.register(acct.close)
    ACCOUNTING = acct
    logger.info("cache accounting: writing %s", path)
    return acct
