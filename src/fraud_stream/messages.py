"""What travels on each topic, and the check every payment has to pass before it is scored."""

from __future__ import annotations

import time

import numpy as np
import orjson

from .model import N_FEATURES


class Rejected(ValueError):
    """The message cannot be scored. The reason goes to the ``rejected`` topic with the original bytes."""


def now_ms() -> float:
    return time.time() * 1000


def pack(value: dict) -> bytes:
    return orjson.dumps(value, option=orjson.OPT_SERIALIZE_NUMPY)


def read_payment(raw: bytes | None) -> dict:
    """Parse and check a payment. ``features`` becomes a float32 array."""
    try:
        m = orjson.loads(raw or b"")
    except orjson.JSONDecodeError as e:
        raise Rejected("not valid JSON") from e
    if not isinstance(m, dict):
        raise Rejected("not an object")
    if not isinstance(m.get("tx_id"), int):
        raise Rejected("tx_id is missing or not a whole number")
    if not isinstance(m.get("period"), str):
        raise Rejected("period is missing")
    parents = m.get("parents")
    if not isinstance(parents, list) or not all(isinstance(p, int) for p in parents):
        raise Rejected("parents is not a list of payment ids")
    if not isinstance(m.get("sent_at"), int | float):
        raise Rejected("sent_at is missing")
    f = m.get("features")
    if not isinstance(f, list) or len(f) != N_FEATURES:
        raise Rejected(f"expected {N_FEATURES} features, got {len(f) if isinstance(f, list) else 'none'}")
    try:
        x = np.array(f, np.float32)
    except (TypeError, ValueError) as e:
        raise Rejected("a feature is not a number") from e
    if not np.isfinite(x).all():
        raise Rejected("a feature is empty or infinite")
    m["features"] = x
    return m
