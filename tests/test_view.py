import time

from fraud_stream import config as c
from fraud_stream.messages import pack
from fraud_stream.view import View


def score(offset, tx=None, **more):
    return pack({"tx_id": tx or offset, "period": "0-35", "offset": offset, "sent_at": 1000.0, "kind": "live",
                 "fraud": 0.1, "graph": 0.1, "forest": 0.1, "novelty": 0.4, "alert": False, "out_of_range": 0.0,
                 "parents": [], "missing_parents": 0, "by": "s", "by_pid": 1} | more)


def test_skipped_and_double_answers_are_counted():
    v = View()
    v.begin(0)
    for o in (0, 1, 3, 3):
        v.apply(c.SCORES, score(o), 1100.0)
    s = v.stats()
    assert (s["skipped"], s["answered_twice"]) == (1, 1)
    v.apply(c.REJECTED, pack({"reason": "x", "offset": 2}), 1100.0)
    assert v.stats()["skipped"] == 0


def test_a_takeover_is_noticed_once():
    v = View()
    for i, pid in enumerate([1, 1, 2, 2]):
        v.apply(c.SCORES, score(i, by_pid=pid), 1000.0 + 500 * i)
    assert v.stats()["takeovers"] == 1 and "0.5 s" in v.events[0]["text"]


def test_a_payment_is_judged_once_whichever_arrives_first():
    v = View()
    v.apply(c.OUTCOMES, pack({"tx_id": 7, "period": "0-35", "fraud": True}), 1.0)
    v.apply(c.SCORES, score(7, alert=True), 1100.0)
    v.apply(c.OUTCOMES, pack({"tx_id": 7, "period": "0-35", "fraud": True}), 1.0)
    v.apply(c.SCORES, score(8, alert=True), 1100.0)
    v.apply(c.OUTCOMES, pack({"tx_id": 8, "period": "0-35", "fraud": False}), 1.0)
    q = v.live_quality()["all"]
    assert (q["caught"], q["false_alarm"], q["precision"], q["recall"]) == (1, 1, 0.5, 1.0)


def test_the_feed_alarm_goes_on_and_off_once():
    v = View()
    for i, share in enumerate([0, 0.04, 0.3, 0.04, 0.3, 0.01]):
        v.apply(c.SCORES, score(i, out_of_range=share), 1100.0)
        assert v.stats()["feed_alarm"] == (i in (2, 3, 4))
    assert len(v.events) == 2


def test_the_path_of_the_money():
    v = View()
    v.apply(c.SCORES, score(1), 1100.0)
    v.apply(c.SCORES, score(2, parents=[1]), 1100.0)
    v.apply(c.SCORES, score(3, parents=[2, 99]), 1100.0)
    p = v.payment(3)
    assert p["links"] == [[2, 3], [1, 2]] and [n["back"] for n in p["nodes"]] == [0, 1, 2]
    assert v.payment(12345) is None


def test_the_delay_covers_only_the_last_minute():
    v, now = View(), time.time() * 1000
    v.apply(c.SCORES, score(0, sent_at=now - 200_000), now - 120_000)  # a slow one, two minutes ago
    v.apply(c.SCORES, score(1, sent_at=now - 30), now)
    assert v.stats()["delay_ms"]["p99"] < 100 and v.stats()["delay_payments"] == 1
    assert len(v.timeline()) == 2  # the chart still shows it
