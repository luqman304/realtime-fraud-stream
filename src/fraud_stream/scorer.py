"""Consume payments, score them, publish the results, exactly once.

Scores, alerts and the consumer position are written in one Kafka transaction. If the process dies at any point the
transaction is thrown away, and the next process starts again from the last position that was committed, so a
payment is never skipped and never scored twice for a reader that only reads committed data.

What the models remember about earlier payments is not saved anywhere: it is rebuilt from the topic itself. Each commit
notes where the oldest period still open begins, so only that part is read again, however long the stream has run.
"""

from __future__ import annotations

import logging
import os
import signal
import socket
import time

import orjson
from confluent_kafka import (
    OFFSET_BEGINNING,
    OFFSET_INVALID,
    Consumer,
    KafkaException,
    Producer,
    TopicPartition,
)

from . import config as c
from .messages import Rejected, now_ms, pack, read_payment
from .model import Scorer
from .producer import create_topics

log = logging.getLogger("scorer")
MAX_BATCH = int(os.environ.get("MAX_BATCH", 500))
OPEN_FOR = int(os.environ.get("OPEN_FOR", 2_000))  # payments; more than the experiments can put between two live ones


class OpenPeriods:
    """Where the periods that may still receive payments begin. Payments of different periods are never connected, so
    nothing before the oldest of these is needed again."""

    def __init__(self):
        self.span: dict[str, list[int]] = {}  # period: first and latest offset

    def add(self, period: str, offset: int) -> None:
        self.span.setdefault(period, [offset, offset])[1] = offset

    def begin(self, position: int) -> int:
        self.span = {p: s for p, s in self.span.items() if s[1] >= position - OPEN_FOR}
        return min((first for first, _ in self.span.values()), default=position)


def rebuild(models: Scorer, partition: TopicPartition, periods: OpenPeriods) -> tuple[int, int]:
    """Read the open periods up to the committed position again, to remember them. Returns (offset, payments read)."""
    reader = Consumer(c.kafka(**{"group.id": "rebuild", "enable.auto.commit": False,
                                 "isolation.level": "read_committed", "enable.partition.eof": True}))
    try:
        start, _ = c.first_and_next(reader, partition.topic)
        if partition.offset in (OFFSET_INVALID, OFFSET_BEGINNING) or partition.offset < 0:
            return start, 0
        models.reset()
        if (partition.metadata or "").isdigit():  # without the note, everything the topic still holds is read
            start = max(start, int(partition.metadata))
        reader.assign([TopicPartition(partition.topic, partition.partition, start)])
        read, position = 0, start
        while position < partition.offset:
            for m in reader.consume(500, timeout=0.1):
                if m.error():  # end of the partition: everything there is has been read
                    position = partition.offset
                    continue
                position = m.offset() + 1
                if m.offset() >= partition.offset:
                    break
                try:
                    p = read_payment(m.value())
                except Rejected:
                    continue
                models.remember(p["period"], p["tx_id"], p["features"], p["parents"])
                periods.add(p["period"], m.offset())
                read += 1
        return partition.offset, read
    finally:
        reader.close()


class Service:
    def __init__(self, name: str | None = None):
        self.name = name or os.environ.get("SCORER_NAME", "scorer-1")
        self.models, self.periods = Scorer(c.MODELS), OpenPeriods()
        # A fixed member name lets a restarted scorer take its partition back at once.
        self.consumer = Consumer(c.kafka(**{
            "group.id": "scorer", "group.instance.id": self.name, "client.id": self.name,
            "enable.auto.commit": False, "auto.offset.reset": "earliest", "isolation.level": "read_committed",
            "session.timeout.ms": int(os.environ.get("SESSION_TIMEOUT_MS", 10_000)),
            "fetch.wait.max.ms": 50}))
        self.producer = Producer(c.kafka(**{
            "transactional.id": "scorer-payments-0", "linger.ms": 0, "client.id": self.name,
            "transaction.timeout.ms": 30_000}))
        self.control = Consumer(c.kafka(**{"group.id": f"control-{self.name}-{socket.gethostname()}",
                                           "auto.offset.reset": "latest", "enable.auto.commit": False}))
        self.pid = int(now_ms())  # which start of the scorer this is
        self.crash = False
        self.running = True
        self.owner = False
        self.out_of_range, self.since_check = 0.0, 0

    def assigned(self, consumer: Consumer, partitions: list[TopicPartition]) -> None:
        if not partitions:
            return
        # Taking over: fence off whoever had this transactional id before, and drop what it left unfinished.
        self.producer.init_transactions(30)
        committed = consumer.committed(partitions, timeout=20)
        for p in committed:
            t, self.periods = time.perf_counter(), OpenPeriods()
            p.offset, read = rebuild(self.models, p, self.periods)
            log.info("took over %s at offset %s, rebuilt %s payments in %.2f s",
                     p.topic, p.offset, read, time.perf_counter() - t)
        consumer.assign(committed)
        self.owner = True

    def lost(self, consumer: Consumer, partitions: list[TopicPartition]) -> None:
        self.owner = False

    def check_control(self) -> None:
        m = self.control.poll(0)
        if m is not None and not m.error() and orjson.loads(m.value()).get("do") == "crash":
            self.crash = self.owner

    def handle(self, batch: list) -> None:
        """One transaction: every message of the batch leaves exactly one record on ``scores`` or ``rejected``."""
        good, bad = [], []
        for m in batch:
            try:
                good.append((m, read_payment(m.value())))
            except Rejected as e:
                bad.append((m, str(e)))
        t = time.perf_counter()
        scores = self.models.score(
            [(p["period"], p["tx_id"], p["features"], p["parents"]) for _, p in good]) if good else []
        model_ms = (time.perf_counter() - t) * 1000 / max(len(good), 1)

        self.since_check += len(good)
        if self.since_check >= 20:
            self.since_check, self.out_of_range = 0, self.models.columns_out_of_range()

        self.producer.begin_transaction()
        for (m, p), s in zip(good, scores, strict=True):
            out = {
                "tx_id": p["tx_id"], "period": p["period"], "offset": m.offset(), "sent_at": p["sent_at"],
                "scored_at": now_ms(), "kind": str(p.get("kind", "live")), "fraud": round(s.fraud, 6),
                "graph": round(s.graph, 6), "forest": round(s.forest, 6), "novelty": round(s.novelty, 6),
                "alert": s.fraud >= self.models.alert_at,
                "parents": p["parents"], "missing_parents": s.missing_parents, "model_ms": round(model_ms, 3),
                "by": self.name, "by_pid": self.pid, "out_of_range": round(self.out_of_range, 4),
            }
            key, body = str(p["tx_id"]), pack(out)
            self.producer.produce(c.SCORES, body, key)
            if out["alert"]:
                self.producer.produce(c.ALERTS, body, key)
        for m, reason in bad:
            self.producer.produce(c.REJECTED, pack({
                "reason": reason, "offset": m.offset(), "at": now_ms(),
                "original": (m.value() or b"")[:500].decode("utf-8", "replace")}))
        if self.crash:  # the worst moment: results written, position not committed
            self.producer.flush(5)
            log.warning("crash requested: dying in the middle of a transaction of %s payments", len(batch))
            os.kill(os.getpid(), signal.SIGKILL)
            os._exit(137)  # process number 1 of a container ignores its own signal
        for m, p in good:
            self.periods.add(p["period"], m.offset())
        last, position = batch[-1], batch[-1].offset() + 1
        self.producer.send_offsets_to_transaction(
            [TopicPartition(last.topic(), last.partition(), position, str(self.periods.begin(position)))],
            self.consumer.consumer_group_metadata(), 20)
        self.producer.commit_transaction(20)

    def run(self) -> None:
        self.consumer.subscribe([c.PAYMENTS], on_assign=self.assigned, on_revoke=self.lost, on_lost=self.lost)
        self.control.subscribe([c.CONTROL])
        while self.running:
            self.check_control()
            first = self.consumer.poll(0.25)
            batch = [] if first is None else [first, *self.consumer.consume(MAX_BATCH - 1, timeout=0)]
            for m in batch:
                if m.error():
                    raise KafkaException(m.error())
            if batch:
                self.handle(batch)
        self.consumer.close()
        self.control.close()

    def stop(self, *_) -> None:
        self.running = False


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    create_topics()
    s = Service()
    signal.signal(signal.SIGTERM, s.stop)
    signal.signal(signal.SIGINT, s.stop)
    s.run()  # any Kafka error ends the process: the supervisor starts a clean one from the committed position


if __name__ == "__main__":
    main()
