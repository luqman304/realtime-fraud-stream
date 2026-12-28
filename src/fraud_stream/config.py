"""Settings, all from the environment, and the Kafka client settings shared by every process."""

from __future__ import annotations

import os
import time
from pathlib import Path

from confluent_kafka import KafkaException, TopicPartition

ROOT = Path(os.environ.get("FRAUD_ROOT", Path(__file__).resolve().parents[2]))
MODELS = Path(os.environ.get("FRAUD_MODELS", ROOT / "models"))
REPLAY = Path(os.environ.get("FRAUD_REPLAY", ROOT / "data/replay.npz"))

PAYMENTS, SCORES, ALERTS = "payments", "scores", "alerts"
OUTCOMES, REJECTED, CONTROL = "outcomes", "rejected", "control"
# One partition for payments on purpose: a payment is scored from the payments it spends, so order matters.
TOPICS = {PAYMENTS: 1, SCORES: 1, ALERTS: 1, OUTCOMES: 1, REJECTED: 1, CONTROL: 1}
RETENTION_MS = int(os.environ.get("RETENTION_MS", 2 * 3600 * 1000))

RATE = float(os.environ.get("RATE", 5))  # payments per second
OUTCOME_DELAY = float(os.environ.get("OUTCOME_DELAY", 60))  # seconds until the truth about a payment arrives


def first_and_next(consumer, topic: str) -> tuple[int, int]:
    """The first offset a topic still holds and the next one it will give. Waits for a topic that was just created."""
    for _ in range(60):
        try:
            return consumer.get_watermark_offsets(TopicPartition(topic, 0), timeout=20)
        except KafkaException:  # no leader yet
            time.sleep(0.5)
    raise TimeoutError(f"topic {topic} has no leader")


def kafka(**more) -> dict:
    """Connection settings. The optional ones are for a managed broker with TLS and a password."""
    conf = {"bootstrap.servers": os.environ.get("KAFKA_BOOTSTRAP", "localhost:9092")}
    for key, env in (
        ("security.protocol", "KAFKA_SECURITY_PROTOCOL"),
        ("sasl.mechanisms", "KAFKA_SASL_MECHANISM"),
        ("sasl.username", "KAFKA_USERNAME"),
        ("sasl.password", "KAFKA_PASSWORD"),
        ("ssl.ca.location", "KAFKA_CA"),
    ):
        if os.environ.get(env):
            conf[key] = os.environ[env]
    return conf | more
