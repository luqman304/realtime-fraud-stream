"""Scoring at arrival time, in plain numpy.

A payment is scored from its own 93 columns and from the payments whose outputs it spends (its parents), which
always arrive before it. Nothing about later payments is used. Because the parents of a payment never change,
their network outputs are computed once and kept, so the cost of a score depends on the number of parents and
not on the size of the graph.
"""

from __future__ import annotations

import json
from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

N_FEATURES = 93
KEEP_PERIODS = 4
FEED_WINDOW = 300  # payments the feed check looks at


class Trees:
    """A forest as flat arrays. Leaves point to themselves, so every tree can be walked in step."""

    def __init__(self, feature, threshold, left, right, value, roots):
        self.feature, self.threshold, self.left, self.right = feature, threshold, left, right
        self.value, self.roots = value, roots
        self.leaf = left == np.arange(len(left))

    def mean(self, x: np.ndarray) -> np.ndarray:
        """Mean leaf value over the trees, for each row of ``x``."""
        rows = np.arange(len(x))[:, None]
        node = np.broadcast_to(self.roots, (len(x), len(self.roots)))
        while not self.leaf[node].all():
            node = np.where(x[rows, self.feature[node]] <= self.threshold[node], self.left[node], self.right[node])
        return self.value[node].mean(axis=1)


def relu(v: np.ndarray) -> np.ndarray:
    return np.maximum(v, 0)


@dataclass
class Score:
    fraud: float  # what the alert is based on
    graph: float  # GraphSAGE alone
    forest: float  # random forest alone
    novelty: float  # isolation forest: how unlike the training data, shown but never used
    known_parents: int
    missing_parents: int


class Scorer:
    """The three models plus what has to be remembered about earlier payments."""

    def __init__(self, folder: Path):
        w = np.load(folder / "weights.npz")
        self.meta = json.loads((folder / "meta.json").read_text())
        self.mean, self.std = w["mean"], w["std"]
        self.layers = [(w[f"own{i}"], w[f"up{i}"], w[f"bias{i}"]) for i in range(2)]
        self.head, self.head_bias = w["head"], w["head_bias"]
        self.forest = Trees(*(w[f"rf_{k}"] for k in ("feature", "threshold", "left", "right", "value", "roots")))
        self.isolation = Trees(*(w[f"if_{k}"] for k in ("feature", "threshold", "left", "right", "value", "roots")))
        self.isolation_scale = float(w["if_scale"])
        self.graph_weight = float(self.meta["graph_weight"])
        self.alert_at = float(self.meta["alert_at"])
        self.feed_low, self.feed_high = w["feed_low"], w["feed_high"]
        self.reset()

    def reset(self) -> None:
        self.periods: OrderedDict[str, dict] = OrderedDict()
        self.window: deque = deque(maxlen=FEED_WINDOW)

    def remember(self, period: str, tx_id: int, features: np.ndarray, parents: list[int]):
        """Add a payment to the memory. Returns what its own score needs.

        Payments of different periods are never connected, so each period has its own memory and only the
        latest few are kept.
        """
        memory = self.periods.get(period)
        if memory is None:
            memory = self.periods[period] = {}
            while len(self.periods) > KEEP_PERIODS:
                self.periods.popitem(last=False)
        self.periods.move_to_end(period)
        known = [memory[p] for p in parents if p in memory]
        x = (features - self.mean) / self.std
        own0, up0, bias0 = self.layers[0]
        h = own0 @ x + bias0
        if known:
            raw = np.mean([k[0] for k in known], axis=0)
            h = h + up0 @ np.mean([k[1] for k in known], axis=0)
            above = np.mean([k[2] for k in known], axis=0)
        else:
            raw, above = np.zeros(N_FEATURES, np.float32), None
        h = relu(h)
        memory[tx_id] = (features, x, h)
        self.window.append(features)
        return h, above, raw, len(known)

    def columns_out_of_range(self) -> float:
        """Share of columns whose recent median lies outside everything seen in training: a sign of a broken feed."""
        if len(self.window) < FEED_WINDOW:
            return 0.0
        median = np.median(np.asarray(self.window), axis=0)
        return float(((median < self.feed_low) | (median > self.feed_high)).mean())

    def score(self, payments: list[tuple]) -> list[Score]:
        """Score ``(period, tx_id, features, parents)`` rows in arrival order."""
        own1, up1, bias1 = self.layers[1]
        graph, rows, counts = [], [], []
        for period, tx_id, features, parents in payments:
            h, above, raw, known = self.remember(period, tx_id, features, parents)
            h2 = own1 @ h + bias1
            if above is not None:
                h2 = h2 + up1 @ above
            logits = self.head @ relu(h2) + self.head_bias
            graph.append(1 / (1 + np.exp(np.clip(logits[0] - logits[1], -60, 60))))  # 60 is already 0 or 1
            rows.append(np.concatenate([features, raw, [np.float32(known)]]))
            counts.append((known, len(parents) - known))
        x = np.asarray(rows, np.float32)
        forest = self.forest.mean(x)
        novelty = 2 ** (-self.isolation.mean(x[:, :N_FEATURES]) / self.isolation_scale)
        w = self.graph_weight
        return [
            Score(float(w * g + (1 - w) * f), float(g), float(f), float(n), known, missing)
            for g, f, n, (known, missing) in zip(graph, forest, novelty, counts, strict=True)
        ]
