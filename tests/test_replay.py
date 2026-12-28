import numpy as np
import pytest

from fraud_stream.producer import Replay
from fraud_stream.replay import arrival_order


def test_every_payment_comes_after_its_parents(small_replay):
    d = np.load(small_replay)
    for i in range(len(d["tx_id"])):
        parents = d["parents"][d["start"][i] : d["start"][i + 1]]
        assert (parents < i).all() and (d["period"][parents] == d["period"][i]).all()
    assert len(d["parents"]) == d["start"][-1] > 100


def test_a_loop_has_no_order():
    with pytest.raises(ValueError, match="loop"):
        arrival_order(2, np.array([0, 1]), np.array([1, 0]), 0)


def test_the_answer_is_never_sent_with_the_payment(small_replay):
    message = Replay(small_replay).message(5, "0-35", "live")
    assert set(message) == {"tx_id", "period", "seq", "kind", "sent_at", "parents", "features"}


def test_the_position_follows_the_clock_and_starts_at_a_period(small_replay):
    r = Replay(small_replay)
    assert (r.period_of(399), r.period_of(400)) == ("0-36", "1-35")
    assert (r.period_start(399), r.period_start(401)) == (200, 400)
