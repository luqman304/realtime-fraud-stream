import numpy as np
import pytest

from fraud_stream.messages import Rejected, pack, read_payment

GOOD = {"tx_id": 1, "period": "0-35", "parents": [2], "sent_at": 1.0, "features": [0.5] * 93}


def test_a_good_payment_survives_the_trip():
    x = np.random.default_rng(0).normal(size=93).astype(np.float32)
    assert (read_payment(pack(GOOD | {"features": x}))["features"] == x).all()


@pytest.mark.parametrize("raw, reason", [
    (None, "JSON"), (b"{oops", "JSON"), (b"[1]", "object"),
    (pack(GOOD | {"tx_id": "1"}), "tx_id"), (pack(GOOD | {"parents": None}), "parents"),
    (pack(GOOD | {"period": 35}), "period"), (pack(GOOD | {"sent_at": None}), "sent_at"),
    (pack(GOOD | {"features": [0.5] * 92}), "got 92"), (pack(GOOD | {"features": ["a"] * 93}), "number"),
    (pack(GOOD | {"features": [None] * 93}), "empty|number"),
])
def test_unusable_messages_say_why(raw, reason):
    with pytest.raises(Rejected, match=reason):
        read_payment(raw)
