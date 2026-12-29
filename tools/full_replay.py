"""Send every held-out payment through Kafka as fast as it goes, then check speed, completeness and accuracy.

    KAFKA_BOOTSTRAP=localhost:9092 python tools/full_replay.py results/full_replay.json
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import orjson
from confluent_kafka import Consumer, TopicPartition

from fraud_stream import config as c
from fraud_stream.producer import Replay, create_topics


def main() -> None:
    create_topics()
    replay = Replay()
    n = replay.n
    scorer = subprocess.Popen([sys.executable, "-m", "fraud_stream.scorer"])
    reader = Consumer(c.kafka(**{"group.id": f"full-{time.time()}", "isolation.level": "read_committed"}))
    reader.assign([TopicPartition(c.SCORES, 0, 0)])
    time.sleep(5)  # let the scorer take its partition, so that its start is not measured

    def send():
        for i in range(n):
            replay.send(i, replay.period_of(i), "burst", i)
        replay.producer.flush(60)

    t = time.perf_counter()
    threading.Thread(target=send, daemon=True).start()
    scores = []
    while len(scores) < n and time.perf_counter() - t < 600:
        scores += [orjson.loads(m.value()) for m in reader.consume(2000, 0.5) if not m.error()]
    seconds = time.perf_counter() - t

    # Pull the plug after all of it, and see how long the next payment waits for a new scorer.
    scorer.kill()
    scorer.wait(20)
    killed = time.perf_counter()
    replay.send(n - 1, replay.period_of(n - 1), "burst", n)
    replay.producer.flush(10)
    scorer = subprocess.Popen([sys.executable, "-m", "fraud_stream.scorer"])
    while not (after := [m for m in reader.consume(1, 1.0) if not m.error()]) and time.perf_counter() - killed < 90:
        pass
    takeover = time.perf_counter() - killed
    scorer.terminate()
    scorer.wait(20)

    y = replay.d["y"]
    alert = np.array([s["alert"] for s in scores])
    ids_ok = [s["tx_id"] for s in scores] == replay.d["tx_id"].tolist()
    period, known = replay.d["period"], y >= 0
    by_period = {}
    for p in np.unique(period):
        m = known & (period == p)
        by_period[int(p)] = {"caught": int((alert & (y == 1))[m].sum()), "missed": int((~alert & (y == 1))[m].sum()),
                             "false_alarms": int((alert & (y == 0))[m].sum())}
    caught, wrong = (alert & (y == 1)).sum(), (alert & (y == 0)).sum()
    precision, recall = caught / (caught + wrong), caught / (y == 1).sum()
    out = {
        "payments": n, "scored": len(scores), "in_order_once_each": ids_ok, "seconds": round(seconds, 1),
        "payments_per_second": round(len(scores) / seconds), "takeover_seconds": round(takeover, 1),
        "alerts": int(alert.sum()),
        "model_ms_per_payment": round(float(np.median([s["model_ms"] for s in scores])), 3),
        "precision": round(float(precision), 4), "recall": round(float(recall), 4),
        "f1": round(float(2 * precision * recall / (precision + recall)), 4),
        "missing_parents": sum(s["missing_parents"] for s in scores), "by_period": by_period,
    }
    Path(sys.argv[1]).parent.mkdir(exist_ok=True)
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    offline = json.loads((c.MODELS / "meta.json").read_text())["results"]["Served blend, the seed in use"]["all"]
    if not after:
        sys.exit("no scorer took over")
    if not ids_ok or abs(out["f1"] - offline["f1"]) > 0.001:
        sys.exit(f"the stream does not match the offline measurement: {offline}")


if __name__ == "__main__":
    main()
