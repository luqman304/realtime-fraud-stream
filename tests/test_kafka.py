"""Against a real broker: kill the scorer in the middle of its work and count what comes out.

    KAFKA_BOOTSTRAP=localhost:9092 pytest -m kafka
"""

import json
import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
from confluent_kafka import Consumer, Producer, TopicPartition

from fraud_stream import config as c
from fraud_stream.messages import pack
from fraud_stream.model import Scorer
from fraud_stream.producer import Replay, create_topics
from fraud_stream.view import View, follow

pytestmark = [pytest.mark.kafka, pytest.mark.skipif("KAFKA_BOOTSTRAP" not in os.environ, reason="no broker")]


def start_scorer(name="scorer-1"):
    return subprocess.Popen([sys.executable, "-m", "fraud_stream.scorer"],
                            env=os.environ | {"SCORER_NAME": name, "MAX_BATCH": "40", "SESSION_TIMEOUT_MS": "6000",
                                              "OPEN_FOR": "40"})


def read(topic, until, timeout=60):
    """Every committed record of a topic, until there are ``until`` of them (or time runs out)."""
    k = Consumer(c.kafka(**{"group.id": f"t{time.time()}", "isolation.level": "read_committed"}))
    k.assign([TopicPartition(topic, 0, 0)])
    out, end = [], time.time() + timeout
    while time.time() < end and len(out) < until:
        out += [json.loads(m.value()) for m in k.consume(500, 0.5) if not m.error()]
    out += [json.loads(m.value()) for m in k.consume(500, 2.0) if not m.error()]  # anything too many?
    k.close()
    return out


def test_killed_scorers_lose_nothing_and_repeat_nothing(small_replay):
    create_topics()
    replay = Replay(small_replay, outcome_delay=0)
    n = replay.n
    control = Producer(c.kafka())
    running = [start_scorer("scorer-1")]
    view, stop = View(), threading.Event()
    threading.Thread(target=follow, args=(view, stop), daemon=True).start()
    try:
        # A first part under normal conditions.
        for i in range(100):
            replay.send(i, replay.period_of(i), "live", i)
        assert replay.producer.flush(10) == 0
        assert len(read(c.SCORES, 100)) == 100

        # It dies with results written and nothing committed; a second one with another name takes over.
        control.produce(c.CONTROL, pack({"do": "crash"}))
        control.flush(5)
        time.sleep(1)
        for i in range(100, n):
            replay.send(i, replay.period_of(i), "live", i)
        replay.producer.produce(c.PAYMENTS, b"{broken", b"0")
        assert replay.producer.flush(10) == 0
        assert running[0].wait(30) == -9
        running.append(start_scorer("scorer-2"))
        scores = read(c.SCORES, n)

        # Unplugged with no warning, then back under its own name.
        running[1].kill()
        for i in range(50):
            replay.send(i, "again", "burst")
        replay.producer.flush(10)
        running.append(start_scorer("scorer-2"))
        scores_after = read(c.SCORES, n + 50)
    finally:
        for p in running:
            p.kill()

    # The next one would read only the period still open: it began after the n payments and the broken message.
    group = Consumer(c.kafka(**{"group.id": "scorer"}))
    [kept] = group.committed([TopicPartition(c.PAYMENTS, 0)], timeout=20)
    group.close()
    assert (kept.offset, kept.metadata) == (n + 51, str(n + 1))

    assert [s["offset"] for s in scores] == list(range(n))  # all, once, in order
    assert len(scores_after) == n + 50
    assert {s["by"] for s in scores} == {"scorer-1", "scorer-2"}
    assert len(read(c.REJECTED, 1)) == 1
    assert sum(s["missing_parents"] for s in scores) == 0  # the memory was rebuilt after the crash

    # The stream gives the same numbers as scoring everything at once without Kafka.
    d, models = replay.d, Scorer(c.MODELS)
    offline = models.score([(replay.period_of(i), int(d["tx_id"][i]), d["x"][i],
                             d["tx_id"][d["parents"][d["start"][i] : d["start"][i + 1]]].tolist()) for i in range(n)])
    np.testing.assert_allclose([s["fraud"] for s in scores], [s.fraud for s in offline], atol=2e-6)

    replay.send_due_outcomes()
    replay.producer.flush(10)
    time.sleep(3)
    stop.set()
    s = view.stats()
    assert (s["skipped"], s["answered_twice"], s["rejected"], s["scored"]) == (0, 0, 1, n + 50)
    q = view.live_quality()["all"]
    assert sum(q[k] for k in ("caught", "missed", "false_alarm", "cleared")) == int((d["y"] >= 0).sum())
