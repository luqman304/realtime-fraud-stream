"""What the API shows: a view built by reading the output topics, kept in memory and never written by anyone else.

It starts from the beginning of the topics, so restarting the API loses nothing that Kafka still holds.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import Counter, OrderedDict, deque

import numpy as np
import orjson
from confluent_kafka import Consumer, TopicPartition

from . import config as c
from .messages import now_ms

log = logging.getLogger("view")
KEEP = 20_000  # payments remembered in detail
WINDOW = 600  # seconds of history on the charts


class View:
    def __init__(self, feed_limit: float = 0.05):
        self.lock = threading.RLock()
        self.payments: OrderedDict[int, dict] = OrderedDict()
        self.outcomes: OrderedDict[int, bool] = OrderedDict()
        self.alerts: deque = deque(maxlen=200)
        self.rejected: deque = deque(maxlen=50)
        self.events: deque = deque(maxlen=30)
        self.seconds: OrderedDict[int, dict] = OrderedDict()
        self.totals: Counter = Counter()
        self.quality: dict[str, Counter] = {}
        self.first: int | None = None  # first payment this view answers for
        self.next = 0  # every payment before this one has its answer
        self.ahead: set[int] = set()  # answers that arrived before an earlier one
        self.lag = {"waiting": 0, "at": 0.0}
        self.feed_limit = feed_limit
        self.out_of_range = 0.0
        self.feed_alarm = False
        self.period: int | None = None  # of the replay; experiments do not count
        self.scorer: tuple | None = None
        self.last_score_ms = 0.0
        self.started = time.time()

    # --- building the view
    def apply(self, topic: str, value: bytes, seen_ms: float) -> None:
        m = orjson.loads(value)
        with self.lock:
            {c.SCORES: self._score, c.OUTCOMES: self._outcome, c.REJECTED: self._rejected}[topic](m, seen_ms)

    def _score(self, m: dict, seen_ms: float) -> None:
        kind = m["kind"]
        self.totals["scored"] += 1
        self.totals[kind] += 1
        self._who(m, seen_ms)
        self._answered(m["offset"])
        m["delay_ms"] = round(seen_ms - m["sent_at"], 1)
        bucket = self._bucket(seen_ms)
        bucket["scored"] += kind != "catch-up"
        if kind in ("live", "catch-up"):
            self.period = int(m["period"].split("-")[1])
        if kind in ("live", "burst"):
            bucket[kind].append(m["delay_ms"])
        self._feed_check(m["out_of_range"], seen_ms)
        if m["alert"]:
            self.totals["alerts"] += 1
            bucket["alerts"] += 1
            self.alerts.appendleft(m["tx_id"])
        if kind in ("live", "catch-up") or m["tx_id"] not in self.payments:
            self.payments[m["tx_id"]] = m
            self.payments.move_to_end(m["tx_id"])
            while len(self.payments) > KEEP:
                self.payments.popitem(last=False)
        self._judge(m["tx_id"])

    def _who(self, m: dict, seen_ms: float) -> None:
        """Notice when another scoring process has taken over."""
        who = (m["by"], m["by_pid"])
        if self.scorer != who:
            if self.scorer is not None:
                gap = (seen_ms - self.last_score_ms) / 1000
                self.totals["takeovers"] += 1
                self.note(f"a new scorer took over, {gap:.1f} s after the last result of the old one", seen_ms)
            self.scorer = who
        self.last_score_ms = seen_ms

    def begin(self, offset: int) -> None:
        self.first = self.next = offset

    def _answered(self, offset: int) -> None:
        """Every payment must get exactly one answer, a score or a rejection. This keeps the count."""
        if self.first is None:
            self.begin(offset)
        if offset < self.first:
            return
        if offset < self.next or offset in self.ahead:
            self.totals["answered_twice"] += 1
            return
        self.ahead.add(offset)
        while self.next in self.ahead:
            self.ahead.remove(self.next)
            self.next += 1

    def _rejected(self, m: dict, seen_ms: float) -> None:
        self.totals["rejected"] += 1
        self._answered(m["offset"])
        self.rejected.appendleft(m)

    def _outcome(self, m: dict, seen_ms: float) -> None:
        self.outcomes[m["tx_id"]] = m["fraud"]
        while len(self.outcomes) > KEEP:
            self.outcomes.popitem(last=False)
        self._judge(m["tx_id"])

    def _judge(self, tx_id: int) -> None:
        """Once a payment has both a score and a confirmed outcome, count it as right or wrong, one time."""
        p, truth = self.payments.get(tx_id), self.outcomes.get(tx_id)
        if p is None or truth is None or p.get("judged") or p["kind"] not in ("live", "catch-up"):
            return
        p["judged"], p["truth"] = True, truth
        q = self.quality.setdefault(p["period"], Counter())
        q[("caught" if p["alert"] else "missed") if truth else ("false_alarm" if p["alert"] else "cleared")] += 1

    def _feed_check(self, out_of_range: float, seen_ms: float) -> None:
        self.out_of_range = out_of_range
        if out_of_range > self.feed_limit and not self.feed_alarm:
            self.feed_alarm = True
            self.note(f"feed alarm: {out_of_range:.0%} of the columns are outside the range seen in training", seen_ms)
        elif out_of_range <= self.feed_limit / 2 and self.feed_alarm:
            self.feed_alarm = False
            self.note("feed alarm over", seen_ms)

    def _bucket(self, ms: float) -> dict:
        s = int(ms // 1000)
        b = self.seconds.get(s)
        if b is None:
            b = self.seconds[s] = {"scored": 0, "alerts": 0, "live": [], "burst": [], "waiting": None}
            while next(iter(self.seconds)) < s - WINDOW:
                self.seconds.popitem(last=False)
        return b

    def note(self, text: str, ms: float | None = None) -> None:
        with self.lock:
            self.events.appendleft({"at": ms or now_ms(), "text": text})

    def set_waiting(self, waiting: int) -> None:
        with self.lock:
            self.lag = {"waiting": waiting, "at": time.time()}
            b = self._bucket(now_ms())
            b["waiting"] = max(waiting, b["waiting"] or 0)

    # --- reading it
    def stats(self) -> dict:
        with self.lock:
            now = int(time.time())
            last = [b for s, b in self.seconds.items() if s >= now - 60]
            delays = [d for b in last for d in b["live"]]
            t = self.totals
            return {
                "scored": t["scored"], "alerts": t["alerts"], "rejected": t["rejected"],
                "per_second": round(sum(b["scored"] for b in last) / 60, 2),
                "waiting": self.lag["waiting"],
                "delay_ms": _percentiles(delays), "delay_payments": len(delays),
                "delay_under_1s": round(float(np.mean(np.array(delays) < 1000)), 4) if delays else None,
                "skipped": max(self.ahead) + 1 - self.next - len(self.ahead) if self.ahead else 0,
                "answered_twice": t["answered_twice"], "takeovers": t["takeovers"],
                "columns_out_of_range": self.out_of_range,
                "feed_alarm": self.feed_alarm, "period": self.period,
                "running_for_s": round(time.time() - self.started),
            }

    def timeline(self, step: int = 5) -> list[dict]:
        with self.lock:
            now = int(time.time())
            groups: dict[int, list] = {}
            for s, b in self.seconds.items():
                if s >= now - WINDOW:
                    groups.setdefault(s // step * step, []).append(b)
            out = []
            for s, bs in sorted(groups.items()):
                delays = [d for b in bs for d in b["live"]]
                waiting = [b["waiting"] for b in bs if b["waiting"] is not None]
                out.append({"at": s, "per_second": sum(b["scored"] for b in bs) / step,
                            "alerts": sum(b["alerts"] for b in bs), "waiting": max(waiting, default=None),
                            "median": _percentiles(delays)["p50"], "p95": _percentiles(delays)["p95"]})
            return out

    def recent_alerts(self, limit: int) -> list[dict]:
        with self.lock:
            return [self._public(self.payments[t]) for t in list(self.alerts)[:limit] if t in self.payments]

    def payment(self, tx_id: int, depth: int = 3) -> dict | None:
        """A payment and the earlier ones its money came through, up to ``depth`` steps back."""
        with self.lock:
            p = self.payments.get(tx_id)
            if p is None:
                return None
            nodes, links, level = {tx_id: self._public(p) | {"back": 0}}, [], [tx_id]
            for back in range(1, depth + 1):
                following = []
                for child in level:
                    for parent in self.payments[child]["parents"][:12]:
                        if parent not in self.payments or len(nodes) >= 60:
                            continue
                        links.append([parent, child])
                        if parent not in nodes:
                            nodes[parent] = self._public(self.payments[parent]) | {"back": back}
                            following.append(parent)
                level = following
            return self._public(p) | {"nodes": list(nodes.values()), "links": links}

    def _public(self, p: dict) -> dict:
        keep = ("tx_id", "period", "kind", "sent_at", "delay_ms", "fraud", "graph", "forest", "novelty", "alert",
                "missing_parents", "by")
        return {k: p[k] for k in keep} | {"parents": len(p["parents"]), "truth": self.outcomes.get(p["tx_id"])}

    def live_quality(self) -> dict:
        with self.lock:
            total: Counter = Counter()
            for q in self.quality.values():
                total.update(q)
            return {"all": _quality(total), "periods": {k: _quality(q) for k, q in self.quality.items()}}


def _percentiles(v: list[float]) -> dict:
    if not v:
        return {"p50": None, "p95": None, "p99": None}
    return {f"p{q}": round(float(x), 1) for q, x in zip((50, 95, 99), np.percentile(v, (50, 95, 99)), strict=True)}


def _quality(q: Counter) -> dict:
    alerts, fraud = q["caught"] + q["false_alarm"], q["caught"] + q["missed"]
    return {k: q[k] for k in ("caught", "missed", "false_alarm", "cleared")} | {
        "precision": round(q["caught"] / alerts, 4) if alerts else None,
        "recall": round(q["caught"] / fraud, 4) if fraud else None}


def follow(view: View, stop: threading.Event) -> None:
    """Read the output topics forever. Only committed results are visible."""
    consumer = Consumer(c.kafka(**{"group.id": f"view-{time.time()}", "enable.auto.commit": False,
                                   "isolation.level": "read_committed", "fetch.wait.max.ms": 50}))
    topics = (c.SCORES, c.OUTCOMES, c.REJECTED)
    view.begin(c.first_and_next(consumer, c.PAYMENTS)[0])
    for t in topics:
        c.first_and_next(consumer, t)
    consumer.assign([TopicPartition(t, 0, 0) for t in topics])
    while not stop.is_set():
        first = consumer.poll(0.25)
        for m in [] if first is None else [first, *consumer.consume(499, timeout=0)]:
            if m.error():
                log.warning("%s", m.error())
                continue
            # When this reader is itself catching up after a restart, the time the broker stored the result is the
            # honest arrival time, not the time it is read again.
            stored = m.timestamp()[1]
            seen = now_ms()
            view.apply(m.topic(), m.value(), stored if seen - stored > 5000 else seen)
    consumer.close()


def watch_lag(view: View, stop: threading.Event) -> None:
    """How many payments are waiting, asked from the broker every second."""
    reader = Consumer(c.kafka(**{"group.id": "scorer", "enable.auto.commit": False}))
    p = TopicPartition(c.PAYMENTS, 0)
    while not stop.wait(1.0):
        try:
            low, high = reader.get_watermark_offsets(p, timeout=5)
            at = reader.committed([p], timeout=5)[0].offset
            view.set_waiting(high - (at if at >= 0 else low))
        except Exception as e:
            log.warning("lag unknown: %s", e)
    reader.close()
