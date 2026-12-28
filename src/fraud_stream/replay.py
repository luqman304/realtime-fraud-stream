"""Turn the Elliptic data into a stream: which payments, in which order, with which parents.

The data has no time inside a period, but it has the flow of money: a payment can only spend what an earlier one
produced. Any order that respects this is possible; the one used here keeps related payments close together in
time by releasing a payment as soon as the last of its parents has been sent, among randomly spread starting points.

    python -m fraud_stream.replay data/replay.npz [--from elliptic.npz]
"""

from __future__ import annotations

import argparse
import csv
import heapq
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from .model import N_FEATURES

URL = "https://data.pyg.org/datasets/elliptic"  # the mirror PyTorch Geometric uses; the data is not in this repo
FIRST_PERIOD = 35  # everything before it was used for training


def arrival_order(n: int, src: np.ndarray, dst: np.ndarray, seed: int) -> np.ndarray:
    """An order in which every payment comes after all of its parents."""
    waiting = np.bincount(dst, minlength=n)
    children: list[list[int]] = [[] for _ in range(n)]
    for s, d in zip(src.tolist(), dst.tolist(), strict=True):
        children[s].append(d)
    rng = np.random.default_rng(seed)
    ready = [(float(t), int(i)) for i, t in zip(np.where(waiting == 0)[0], rng.random((waiting == 0).sum()),
                                                strict=True)]
    heapq.heapify(ready)
    order = []
    while ready:
        t, i = heapq.heappop(ready)
        order.append(i)
        for c in children[i]:
            waiting[c] -= 1
            if waiting[c] == 0:
                heapq.heappush(ready, (t + float(rng.exponential(0.01)), c))
    if len(order) != n:
        raise ValueError("the payments form a loop, so they have no possible order")
    return np.array(order)


def build(tx_id, period, x, y, src, dst) -> dict[str, np.ndarray]:
    """Sort by period, then arrival. Parents are stored as positions: parents[start[i]:start[i + 1]]."""
    order = []
    for p in np.unique(period):
        members = np.where(period == p)[0]
        place = np.full(len(period), -1)
        place[members] = np.arange(len(members))
        inside = (place[src] >= 0) & (place[dst] >= 0)
        order.append(members[arrival_order(len(members), place[src[inside]], place[dst[inside]], int(p))])
    order = np.concatenate(order)
    place = np.empty(len(order), np.int64)
    place[order] = np.arange(len(order))
    s, d = place[src], place[dst]
    by_child = np.lexsort((s, d))
    return dict(tx_id=tx_id[order], period=period[order].astype(np.int16), x=x[order].astype(np.float32),
                y=y[order].astype(np.int8), parents=s[by_child].astype(np.int32),
                start=np.searchsorted(d[by_child], np.arange(len(order) + 1)).astype(np.int32))


def _rows(name: str):
    with urllib.request.urlopen(f"{URL}/{name}.zip", timeout=120) as r:
        archive = zipfile.ZipFile(io.BytesIO(r.read()))
    member = next(m for m in archive.namelist() if m.endswith(name))
    yield from csv.reader(io.TextIOWrapper(archive.open(member)))


def download() -> dict[str, np.ndarray]:
    ids, periods, rows = [], [], []
    for r in _rows("elliptic_txs_features.csv"):
        if int(float(r[1])) >= FIRST_PERIOD:
            ids.append(int(r[0]))
            periods.append(int(float(r[1])))
            rows.append(np.array(r[2 : 2 + N_FEATURES], np.float32))
    at = {t: i for i, t in enumerate(ids)}
    y = np.full(len(ids), -1)
    classes = _rows("elliptic_txs_classes.csv")
    next(classes)
    for t, k in classes:
        if int(t) in at:
            y[at[int(t)]] = {"1": 1, "2": 0}.get(k, -1)
    edges = _rows("elliptic_txs_edgelist.csv")
    next(edges)
    pairs = np.array([(at[int(a)], at[int(b)]) for a, b in edges if int(a) in at and int(b) in at])
    return build(np.array(ids), np.array(periods), np.stack(rows), y, pairs[:, 0], pairs[:, 1])


def from_graph(path: Path) -> dict[str, np.ndarray]:
    """The same from the elliptic.npz that gnn-fraud-detection writes, without downloading."""
    with np.load(path) as g:
        keep = g["time_step"] >= FIRST_PERIOD
        place = np.cumsum(keep) - 1
        src, dst = g["edge_index"]
        inside = keep[src] & keep[dst]
        return build(g["tx_id"][keep], g["time_step"][keep], g["x"][keep][:, :N_FEATURES], g["y"][keep],
                     place[src[inside]], place[dst[inside]])


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("out", type=Path)
    a.add_argument("--from", dest="graph", type=Path)
    args = a.parse_args()
    data = from_graph(args.graph) if args.graph else download()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **data)  # not compressed: loading must be quick on a tiny machine
    print(f"{len(data['tx_id'])} payments, {len(data['parents'])} links, {int((data['y'] == 1).sum())} known fraud")


if __name__ == "__main__":
    main()
