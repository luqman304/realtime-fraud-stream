import numpy as np
import pytest

from fraud_stream import config, replay


@pytest.fixture(scope="session")
def parity():
    return np.load(config.ROOT / "tests/parity.npz")


@pytest.fixture(scope="session")
def small_replay(tmp_path_factory):
    """400 invented payments in two periods, with the shape of the real ones."""
    rng = np.random.default_rng(1)
    n = 400
    period = np.repeat([35, 36], n // 2)
    pairs = [(p, i) for i in range(n) if i % 200 > 3 for p in rng.integers(i // 200 * 200, i, rng.integers(0, 3))]
    pairs = np.array(sorted(set(map(tuple, np.array(pairs).tolist()))))
    shuffle = rng.permutation(n)
    data = replay.build(1000 + shuffle, period, rng.normal(size=(n, 93)),
                        rng.integers(-1, 2, n), pairs[:, 0], pairs[:, 1])
    path = tmp_path_factory.mktemp("data") / "replay.npz"
    np.savez(path, **data)
    return path
