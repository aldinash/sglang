"""Hold one big prefill while requests decode, within its TTFT deadline; the
small prefills behind it are admitted as usual."""

from typing import Iterable, Optional, Tuple

# Arbitrary; bounds the prefix lookups of one scheduler pass.
MAX_WAITING_REQS = 8


def big_prefill_to_hold(
    *,
    now: float,
    num_waiting: int,
    waiting: Iterable[Tuple[float, int]],
    num_decoding: int,
    chunk_in_progress: bool,
    min_decode_reqs: int,
    min_uncached_tokens: int,
    ttft_target_s: float,
    prefill_tokens_per_s: float,
    margin_s: float,
) -> Tuple[Optional[int], str]:
    """The position in `waiting`, the (entry time, uncached tokens) of each waiting
    request in admission order, of the prefill to hold; else None and why not."""
    if chunk_in_progress:
        return None, "chunk"
    if num_decoding < min_decode_reqs:
        return None, "decoders"
    if num_waiting > MAX_WAITING_REQS:
        return None, "queue"
    big = None
    small_tokens = 0
    for index, (entry_time, uncached_tokens) in enumerate(waiting):
        if uncached_tokens < min_uncached_tokens:
            small_tokens += uncached_tokens
        elif big is not None:
            return None, "other_big"
        else:
            big = index, entry_time, uncached_tokens
    if big is None:
        return None, "no_big"
    index, entry_time, uncached_tokens = big
    # The small prefills waiting run before the held one.
    prefill_s = (uncached_tokens + small_tokens) / prefill_tokens_per_s
    if now >= entry_time + ttft_target_s - prefill_s - margin_s:
        return None, "deadline"
    return index, "hold"
