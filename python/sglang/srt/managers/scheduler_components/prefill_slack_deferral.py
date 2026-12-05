"""Hold a big prefill while requests decode, within the request's own TTFT deadline."""


def should_hold_prefill(
    *,
    now: float,
    entry_time: float,
    uncached_tokens: int,
    num_decoding: int,
    chunk_in_progress: bool,
    min_decode_reqs: int,
    min_uncached_tokens: int,
    ttft_target_s: float,
    prefill_tokens_per_s: float,
    margin_s: float,
) -> bool:
    if (
        chunk_in_progress
        or num_decoding < min_decode_reqs
        or uncached_tokens < min_uncached_tokens
    ):
        return False
    prefill_s = uncached_tokens / prefill_tokens_per_s
    return now < entry_time + ttft_target_s - prefill_s - margin_s
