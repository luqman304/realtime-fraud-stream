"""The numpy scorer must give the answers PyTorch and scikit-learn gave when the models were trained."""

import numpy as np
import pytest

from fraud_stream import config
from fraud_stream.model import FEED_WINDOW, KEEP_PERIODS, Scorer


@pytest.fixture()
def scorer():
    return Scorer(config.MODELS)


def rows(parity, period="p"):
    parents = {i: [] for i in range(len(parity["x"]))}
    for a, b in parity["pairs"].T:
        parents[int(b)].append(int(a))
    return [(period, i, x, parents[i]) for i, x in enumerate(parity["x"])]


@pytest.mark.parametrize("batch", [1, 7, 60])
def test_same_as_the_libraries_it_was_trained_with(scorer, parity, batch):
    data = rows(parity)
    got = [s for i in range(0, len(data), batch) for s in scorer.score(data[i : i + batch])]
    np.testing.assert_allclose([s.graph for s in got], parity["graph"], atol=1e-5)
    np.testing.assert_allclose([s.forest for s in got], parity["forest"], atol=1e-9)
    np.testing.assert_allclose([s.novelty for s in got], parity["novelty"], atol=1e-9)


def test_later_payments_change_nothing(scorer, parity):
    data = rows(parity)
    alone = scorer.score(data[:30])
    scorer.reset()
    assert [s.fraud for s in scorer.score(data)[:30]] == pytest.approx([s.fraud for s in alone])


def test_a_missing_parent_is_reported_and_does_not_stop_the_stream(scorer, parity):
    x = parity["x"][0]
    s = scorer.score([("p", 1, x, [999])])[0]
    assert (s.known_parents, s.missing_parents) == (0, 1)
    assert s.fraud == pytest.approx(scorer.score([("q", 1, x, [])])[0].fraud)


def test_periods_do_not_see_each_other_and_old_ones_are_dropped(scorer, parity):
    x = parity["x"][0]
    for i in range(KEEP_PERIODS + 3):
        scorer.score([(f"p{i}", 1, x, [])])
    assert len(scorer.periods) == KEEP_PERIODS
    assert scorer.score([("new", 2, x, [1])])[0].missing_parents == 1


def test_shifted_columns_are_noticed_and_normal_ones_are_not(scorer):
    rng = np.random.default_rng(0)
    x = (scorer.feed_low + rng.random((FEED_WINDOW, 93)) * (scorer.feed_high - scorer.feed_low)).astype(np.float32)
    scorer.score([("p", i, row, []) for i, row in enumerate(x[:-1])])
    assert scorer.columns_out_of_range() == 0  # not enough payments to say anything
    scorer.score([("p", 999, x[-1], [])])
    assert scorer.columns_out_of_range() == 0
    scorer.score([("p", 1000 + i, row, []) for i, row in enumerate(np.roll(x, 1, axis=1))])
    assert scorer.columns_out_of_range() > 0.2
