"""Replay the payments no model was trained on, at a steady rate, as if the stream had never stopped.

The position follows the clock, so everyone sees the same payment at the same time and a restart lands where the
stream would have been. After a pause the producer first sends the current period up to that point ("catch-up"),
because later payments need their parents. The truth about a payment follows on ``outcomes`` after a delay.
"""

from __future__ import annotations

import heapq
import logging
import signal
import time

import numpy as np
import orjson
from confluent_kafka import Consumer, KafkaError, KafkaException, Producer, TopicPartition
from confluent_kafka.admin import AdminClient, NewTopic

from . import config as c
from .messages import now_ms, pack

log = logging.getLogger("producer")
EPOCH = 1_798_416_000  # 28 Dec 2026, 00:00 UTC
BURST, BAD_FEED = 1000, 300


def create_topics() -> None:
    """Every process calls this when it starts, so none has to wait for another."""
    settings = {"retention.ms": str(c.RETENTION_MS)}
    admin = AdminClient(c.kafka())  # kept in a variable: without it the answers never arrive
    made = admin.create_topics([NewTopic(t, n, 1, config=settings) for t, n in c.TOPICS.items()])
    for f in made.values():
        try:
            f.result(60)
        except KafkaException as e:
            if e.args[0].code() != KafkaError.TOPIC_ALREADY_EXISTS:
                raise


class Replay:
    def __init__(self, path=None, rate: float = c.RATE, outcome_delay: float = c.OUTCOME_DELAY):
        self.d = dict(np.load(path or c.REPLAY))
        self.n, self.rate, self.outcome_delay = len(self.d["tx_id"]), rate, outcome_delay
        self.producer = Producer(c.kafka(**{"enable.idempotence": True, "linger.ms": 5, "client.id": "producer"}))
        self.due: list[tuple[float, int, bytes, bytes]] = []  # outcomes waiting for their time
        self.running = True

    # --- what is sent
    def message(self, i: int, period: str, kind: str, seq: int | None = None, roll: int = 0) -> dict:
        d, s = self.d, slice(self.d["start"][i], self.d["start"][i + 1])
        x = d["x"][i]
        return {"tx_id": int(d["tx_id"][i]), "period": period, "seq": seq, "kind": kind, "sent_at": now_ms(),
                "parents": d["tx_id"][d["parents"][s]].tolist(), "features": np.roll(x, roll) if roll else x}

    def send(self, i: int, period: str, kind: str, seq: int | None = None, roll: int = 0) -> None:
        body = self.message(i, period, kind, seq, roll)
        key = str(body["tx_id"]).encode()
        while True:
            try:
                self.producer.produce(c.PAYMENTS, pack(body), key)
                break
            except BufferError:
                self.producer.poll(0.1)
        if self.d["y"][i] >= 0 and kind in ("live", "catch-up"):
            truth = pack({"tx_id": body["tx_id"], "period": period, "fraud": bool(self.d["y"][i])})
            wait = self.outcome_delay if kind == "live" else 0
            heapq.heappush(self.due, (time.time() + wait, seq or 0, key, truth))

    def send_due_outcomes(self) -> None:
        while self.due and self.due[0][0] <= time.time():
            _, _, key, truth = heapq.heappop(self.due)
            self.producer.produce(c.OUTCOMES, truth, key)

    # --- where the stream is
    def position(self) -> int:
        return int((time.time() - EPOCH) * self.rate)

    def period_of(self, seq: int) -> str:
        return f"{seq // self.n}-{self.d['period'][seq % self.n]}"

    def period_start(self, seq: int) -> int:
        first = int(np.searchsorted(self.d["period"], self.d["period"][seq % self.n]))
        return seq // self.n * self.n + first

    def last_sent(self) -> int | None:
        """The position of the last scheduled payment on the topic, so that a restart continues after it."""
        reader = Consumer(c.kafka(**{"group.id": "producer-position", "enable.auto.commit": False}))
        try:
            low, high = reader.get_watermark_offsets(TopicPartition(c.PAYMENTS, 0), timeout=20)
            at = max(low, high - 3 * BURST)
            if at >= high:
                return None
            reader.assign([TopicPartition(c.PAYMENTS, 0, at)])
            last = None
            while at < high and (batch := reader.consume(500, timeout=5)):
                for m in batch:
                    at = m.offset() + 1
                    try:
                        last = orjson.loads(m.value()).get("seq") or last
                    except (orjson.JSONDecodeError, AttributeError):
                        continue
            return last
        finally:
            reader.close()

    # --- experiments started from the dashboard
    def experiment(self, what: str) -> None:
        tag = f"{what}-{int(time.time())}"
        if what in ("burst", "bad-feed"):
            period = np.random.default_rng().choice(np.unique(self.d["period"]))
            first = int(np.searchsorted(self.d["period"], period))
            for i in range(first, first + (BURST if what == "burst" else BAD_FEED)):
                self.send(i, tag, what, roll=1 if what == "bad-feed" else 0)
        elif what == "broken-message":
            body = self.message(0, tag, what)
            self.producer.produce(c.PAYMENTS, b'{"tx_id": 12, "features": [0.1, ', b"12")
            self.producer.produce(c.PAYMENTS, pack(body | {"features": body["features"][:90]}), b"12")
            self.producer.produce(c.PAYMENTS, pack(body | {"features": [None, *body["features"][1:].tolist()]}), b"12")
        log.info("experiment: %s", what)

    def run(self) -> None:
        create_topics()
        control = Consumer(c.kafka(**{"group.id": f"control-producer-{time.time()}", "auto.offset.reset": "latest",
                                      "enable.auto.commit": False}))
        control.subscribe([c.CONTROL])
        now, last = self.position(), self.last_sent()
        seq = max(self.period_start(now), (last or -1) + 1)
        log.info("clock says %s, starting at %s", now, seq)
        caught_up = now
        while self.running:
            target = self.position()
            while seq <= target and self.running:
                kind = "catch-up" if seq < caught_up else "live"
                self.send(seq % self.n, self.period_of(seq), kind, seq)
                seq += 1
                if kind == "catch-up" and seq % 200 == 0:
                    self.producer.poll(0)
            self.send_due_outcomes()
            m = control.poll(0)
            if m is not None and not m.error():
                self.experiment(orjson.loads(m.value()).get("do"))
            self.producer.poll(0)
            time.sleep(min(0.05, 0.5 / self.rate))
        self.producer.flush(5)
        control.close()

    def stop(self, *_) -> None:
        self.running = False


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    r = Replay()
    signal.signal(signal.SIGTERM, r.stop)
    signal.signal(signal.SIGINT, r.stop)
    r.run()


if __name__ == "__main__":
    main()
