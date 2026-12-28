"""Train what the stream serves, and measure it on the 15 periods no model has seen.

Reuses the data loader, network and training loop of github.com/luqman304/gnn-fraud-detection, with one change:
messages flow only from earlier payments to later ones, and the 72 published "aggregated" columns are left out
because they also summarise later payments. The blend is chosen on periods 30 to 34 with models trained on 1 to 29;
the served models are then refitted on 1 to 34 and tested on 35 to 49. .github/workflows/train.yml runs this.

    gnnfraud prepare && python training/train.py --graph data/processed/elliptic.npz
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import torch
from gnn_fraud import training as original
from gnn_fraud.data import TemporalSplit, TxGraph
from gnn_fraud.metrics import illicit_metrics
from gnn_fraud.training import GNNConfig, Standardizer, _fit_network
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import average_precision_score

from fraud_stream.model import FEED_WINDOW
from fraud_stream.replay import build

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
ALERT_AT = 0.5  # fixed in advance by the protocol of gnn-fraud-detection
FEED_LIMIT = 0.05  # share of columns out of range that counts as a broken feed


def arrival_columns(g: TxGraph) -> np.ndarray:
    """A payment's own columns, the average of its parents' columns, and how many parents it has."""
    x, (src, dst) = g.features("local"), g.edge_index
    count = np.bincount(dst, minlength=g.num_nodes).astype(np.float32)
    total = np.zeros_like(x)
    np.add.at(total, dst, x[src])
    return np.hstack([x, total / np.maximum(count, 1)[:, None], count[:, None]]).astype(np.float32)


def flat(trees, value) -> dict[str, np.ndarray]:
    """scikit-learn trees as the flat arrays that fraud_stream.model.Trees walks."""
    out = {k: [] for k in ("feature", "threshold", "left", "right", "value", "roots")}
    at = 0
    for t in trees:
        n, me = t.node_count, np.arange(t.node_count)
        leaf = t.children_left == -1
        out["roots"].append([at])
        out["feature"].append(np.where(leaf, 0, t.feature))
        out["threshold"].append(np.where(leaf, 0.0, t.threshold))
        out["left"].append(at + np.where(leaf, me, t.children_left))
        out["right"].append(at + np.where(leaf, me, t.children_right))
        out["value"].append(value(t))
        at += n
    kinds = dict(feature=np.int16, threshold=np.float64, value=np.float64)
    return {k: np.concatenate(v).astype(kinds.get(k, np.int32)) for k, v in out.items()}


def average_path(n: np.ndarray) -> np.ndarray:
    """Average depth of an unsuccessful search in a tree of ``n`` points (Liu et al., 2008)."""
    n = np.asarray(n, float)
    big = 2 * (np.log(np.maximum(n, 2) - 1) + np.euler_gamma) - 2 * (n - 1) / np.maximum(n, 1)
    return np.where(n <= 1, 0.0, np.where(n == 2, 1.0, big))


def windows(v: np.ndarray) -> np.ndarray:
    n = len(v) // FEED_WINDOW
    return v[: n * FEED_WINDOW].reshape(n, FEED_WINDOW, *v.shape[1:])


def in_arrival_order(g: TxGraph, keep: np.ndarray) -> np.ndarray:
    place, (src, dst) = np.cumsum(keep) - 1, g.edge_index
    inside = keep[src] & keep[dst]
    return build(g.tx_id[keep], g.time_step[keep], g.features("local")[keep], g.y[keep],
                 place[src[inside]], place[dst[inside]])["x"]


def feed_check(g: TxGraph, iso: IsolationForest) -> tuple[np.ndarray, np.ndarray, dict]:
    """Two ways to notice that the feed is broken, on windows of consecutive payments.

    Columns: the share of columns whose median in the window is outside the range of all training windows.
    Isolation forest: whether the mean score of the window is outside the range of all training windows.
    """
    train, test = in_arrival_order(g, g.time_step <= 34), in_arrival_order(g, g.time_step > 34)
    medians, novelty = np.median(windows(train), axis=1), windows(-iso.score_samples(train)).mean(axis=1)
    low, high = medians.min(axis=0), medians.max(axis=0)
    some = np.random.default_rng(0).choice(93, 10, replace=False)
    cases = {
        "nothing (false alarms)": test,
        "columns shifted by one": np.roll(test, 1, axis=1),
        "values ten times too large": test * 10,
        "ten columns arrive as zero": np.where(np.isin(np.arange(93), some), 0, test),
        "all columns arrive as zero": np.zeros_like(test),
    }
    report = {}
    for name, x in cases.items():
        m, n = np.median(windows(x), axis=1), windows(-iso.score_samples(x)).mean(axis=1)
        outside = ((m < low) | (m > high)).mean(axis=1)
        report[name] = {"columns": round(float((outside > FEED_LIMIT).mean()), 4),
                        "isolation_forest": round(float(((n < novelty.min()) | (n > novelty.max())).mean()), 4)}
    return low.astype(np.float32), high.astype(np.float32), report


def isolation_depth(t) -> np.ndarray:
    depth = np.zeros(t.node_count)
    for i in range(t.node_count):  # children always come after their parent
        for c in (t.children_left[i], t.children_right[i]):
            if c != -1:
                depth[c] = depth[i] + 1
    return depth + average_path(t.n_node_samples)


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--graph", type=Path, required=True)
    a.add_argument("--seeds", type=int, default=3)
    a.add_argument("--device", default="cpu")
    a.add_argument("--jobs", type=int, default=2)
    args = a.parse_args()

    g = TxGraph.load(args.graph)
    masks, step = TemporalSplit().masks(g), g.time_step
    y = np.clip(g.y, 0, 1).astype(np.int64)
    local, wide = g.features("local"), arrival_columns(g)
    edges, yt = torch.from_numpy(g.edge_index), torch.from_numpy(y)
    mt = {k: torch.from_numpy(v) for k, v in masks.items()}
    cfg = GNNConfig(lr=0.01, illicit_weight=0.5, device=args.device)

    def probability(model, x):
        model.eval()
        with torch.no_grad():
            return torch.softmax(model(x, edges), 1)[:, 1].numpy()

    def forest(mask, seed):
        rf = RandomForestClassifier(100, max_features=50, n_jobs=args.jobs, random_state=seed)
        return rf.fit(wide[mask], y[mask])

    # --- choices, on periods 30 to 34
    early, final, val_scores, test_scores = [], [], [], []
    for seed in range(args.seeds):
        x = torch.from_numpy(Standardizer.fit(local[step <= 29]).transform(local))
        net, epochs, _ = _fit_network("sage", x, edges, yt, mt["train"], mt["val"], cfg, seed)
        rf = forest(masks["train"], seed)
        early.append((probability(net, x), rf.predict_proba(wide)[:, 1]))
        scaler = Standardizer.fit(local[step <= 34])
        x = torch.from_numpy(scaler.transform(local))
        net, _, _ = _fit_network("sage", x, edges, yt, mt["fit"], None, cfg, seed, epochs=epochs)
        rf = forest(masks["fit"], seed)
        final.append((net, scaler, rf, probability(net, x), rf.predict_proba(wide)[:, 1], epochs))
        print("seed", seed, "done", flush=True)

    val, test = masks["val"], masks["test"]
    weights = [0.0, 0.25, 0.5, 0.75, 1.0]
    for w in weights:
        val_scores.append(np.mean([average_precision_score(y[val], (w * a + (1 - w) * b)[val]) for a, b in early]))
        test_scores.append(np.mean([average_precision_score(y[test], (w * f[3] + (1 - w) * f[4])[test])
                                    for f in final]))
        print(f"graph weight {w}: validation PR-AUC {val_scores[-1]:.4f}  test {test_scores[-1]:.4f}")
    # Within a thousandth of the best, prefer the blend that uses both models.
    close = [w for w, s in zip(weights, val_scores, strict=True) if s >= max(val_scores) - 0.001]
    weight = min(close, key=lambda w: abs(w - 0.5))

    # Would a lower level, picked on validation so that 90% of its alerts are right, keep that promise later?
    blend = weight * early[0][0] + (1 - weight) * early[0][1]
    right = {round(float(t), 2): float(y[val][blend[val] >= t].mean()) for t in np.arange(0.2, 0.5, 0.05)}
    lower = next((t for t, p in right.items() if p >= 0.9), ALERT_AT)

    def table(p, at=ALERT_AT):
        labelled = {"all": test, "35-42": test & (step < 43), "43-49": test & (step >= 43)}
        return {k: {n: round(v, 4) for n, v in illicit_metrics(y[m], p[m], at).items()} for k, m in labelled.items()}

    def average(tables):
        return {k: {n: round(float(np.mean([t[k][n] for t in tables])), 4) for n in tables[0][k]} for k in tables[0]}

    results = {
        "GraphSAGE, arrival-time graph": average([table(f[3]) for f in final]),
        "Random forest, arrival-time columns": average([table(f[4]) for f in final]),
        "Served blend": average([table(weight * f[3] + (1 - weight) * f[4]) for f in final]),
    }
    served = weight * final[0][3] + (1 - weight) * final[0][4]
    results["Served blend, the seed in use"] = table(served)
    low_level = table(served, lower)["all"]
    lower_level = {"level": lower, "precision_on_validation": round(right.get(lower, 0), 4),
                   "precision": low_level["precision"], "recall": low_level["recall"], "f1": low_level["f1"]}

    # --- the original model: trained and tested with everything visible, then with only earlier payments visible
    whole, dropped = [], []
    everything = original._edge_tensor
    for seed in range(args.seeds):
        m = original.train_gnn("sage", g, TemporalSplit(), "all", seed, cfg)
        whole.append(table(m.predict_proba(g)))
        original._edge_tensor = lambda graph: torch.from_numpy(graph.edge_index)
        dropped.append(table(m.predict_proba(g)))
        original._edge_tensor = everything
        print("original seed", seed, "done", flush=True)
    results["Original GraphSAGE, whole graph visible"] = average(whole)
    results["Original GraphSAGE, dropped into the stream"] = average(dropped)

    # --- isolation forest: can it find fraud, or at least a broken feed?
    iso = IsolationForest(n_estimators=100, max_samples=256, n_jobs=args.jobs, random_state=0).fit(local[step <= 34])
    novelty = -iso.score_samples(local)
    feed_low, feed_high, feed_report = feed_check(g, iso)
    iso_report = {"fraud_average_precision": round(float(average_precision_score(y[test], novelty[test])), 4),
                  "fraud_base_rate": round(float(y[test].mean()), 4)}
    rng = np.random.default_rng(0)

    # --- does retraining with the fraud confirmed so far bring detection back after the market shutdown?
    retrained = {}
    for t in range(35, 50):
        past, now = (g.y >= 0) & (step < t), (g.y >= 0) & (step == t)
        fresh = forest(past, 0).predict_proba(wide)[:, 1]
        retrained[t] = {"fraud_payments": int(y[now].sum()),
                        "frozen": round(float(average_precision_score(y[now], final[0][4][now])), 3),
                        "retrained": round(float(average_precision_score(y[now], fresh[now])), 3)}

    # --- save the first seed as plain arrays
    net, scaler, rf, *_ = final[0]
    sd = {k: v.numpy() for k, v in net.state_dict().items()}
    arrays = dict(mean=scaler.mean, std=scaler.std, head=sd["head.weight"], head_bias=sd["head.bias"],
                  feed_low=feed_low, feed_high=feed_high)
    for i in range(2):
        arrays[f"up{i}"], arrays[f"bias{i}"] = sd[f"layers.{i}.lin_l.weight"], sd[f"layers.{i}.lin_l.bias"]
        arrays[f"own{i}"] = sd[f"layers.{i}.lin_r.weight"]
    rf_value = lambda t: t.value[:, 0, 1] / t.value[:, 0].sum(axis=1)  # noqa: E731
    arrays |= {f"rf_{k}": v for k, v in flat([e.tree_ for e in rf.estimators_], rf_value).items()}
    arrays |= {f"if_{k}": v for k, v in flat([e.tree_ for e in iso.estimators_], isolation_depth).items()}
    arrays["if_scale"] = average_path(np.array(256))
    (ROOT / "models").mkdir(exist_ok=True)
    np.savez_compressed(ROOT / "models/weights.npz", **arrays)
    meta = dict(graph_weight=weight, alert_at=ALERT_AT, feed_limit=FEED_LIMIT, trained_on="periods 1 to 34",
                seeds=args.seeds, results=results, lower_level=lower_level,
                validation_average_precision_by_graph_weight=dict(zip(map(str, weights), val_scores, strict=True)),
                isolation=iso_report, feed_check=feed_report, retraining=retrained)
    (ROOT / "models/meta.json").write_text(json.dumps(meta, indent=1))

    # --- invented payments with the answers of PyTorch and scikit-learn, so the numpy scorer can be tested anywhere
    n = 60
    x = (rng.normal(size=(n, 93)) * scaler.std + scaler.mean).astype(np.float32)
    pairs = np.array([(p, c) for c in range(1, n) for p in rng.choice(c, min(c, rng.integers(0, 4)), False)]).T
    toy = TxGraph(x=x, edge_index=pairs, y=np.zeros(n), time_step=np.ones(n), tx_id=np.arange(n), n_local=93)
    with torch.no_grad():
        graph = torch.softmax(net(torch.from_numpy(scaler.transform(x)), torch.from_numpy(pairs)), 1)[:, 1].numpy()
    np.savez_compressed(ROOT / "tests/parity.npz", x=x, pairs=pairs, graph=graph,
                        forest=rf.predict_proba(arrival_columns(toy))[:, 1], novelty=-iso.score_samples(x))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
