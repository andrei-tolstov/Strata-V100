"""Core request helpers shared by family modules (e.g., serve/nemochonk_kind.py)."""
from __future__ import annotations


def top_logprobs(req: dict):
    """The K for the engine's logprobs=K, or None when the request did not ask."""
    lp = req.get("logprobs")
    if lp is True:
        k = req.get("top_logprobs")
        return max(0, min(20, k)) if isinstance(k, int) and not isinstance(k, bool) else 0
    if isinstance(lp, int) and not isinstance(lp, bool) and lp >= 0:
        return min(20, lp)
    return None
