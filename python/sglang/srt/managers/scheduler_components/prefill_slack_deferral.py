"""Hold a big prefill while requests decode, within the TTFT deadlines of the queue."""

from itertools import chain
from typing import Iterable, Tuple

# Arbitrary; bounds the prefix lookups of one scheduler pass.
MAX_WAITING_REQS = 8


def should_hold_prefill(
    *,
    now: float,
    waiting: Iterable[Tuple[float, int]],
    num_decoding: int,
    chunk_in_progress: bool,
    min_decode_reqs: int,
    min_uncached_tokens: int,
    ttft_target_s: float,
    prefill_tokens_per_s: float,
    margin_s: float,
) -> bool:
    """Whether to hold the head of `waiting`, the (entry time, uncached tokens) of each
    waiting request in admission order; read lazily and only as far as needed."""
    if chunk_in_progress or num_decoding < min_decode_reqs:
        return False
    waiting = iter(waiting)
    head = next(waiting, None)
    if head is None or head[1] < min_uncached_tokens:
        return False
    queued_tokens = 0
    for entry_time, uncached_tokens in chain((head,), waiting):
        # A prefill finishes after the prefills queued ahead of it.
        queued_tokens += uncached_tokens
        prefill_s = queued_tokens / prefill_tokens_per_s
        if now >= entry_time + ttft_target_s - prefill_s - margin_s:
            return False
    return True
