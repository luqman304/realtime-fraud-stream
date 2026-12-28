"""Draw the whole page against the real API code, in the states a visitor can meet."""

import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from fraud_stream import api
from fraud_stream import config as c
from fraud_stream.messages import pack
from fraud_stream.view import View

requests = pytest.importorskip("requests")
testing = pytest.importorskip("streamlit.testing.v1")
PAGE = c.ROOT / "dashboard/app.py"


def feed(view, offset, kind, period, **more):
    now = time.time() * 1000
    view.apply(c.SCORES, pack({
        "tx_id": 100 + offset, "period": period, "offset": offset, "sent_at": now - 20, "kind": kind, "fraud": 0.1,
        "graph": 0.1, "forest": 0.1, "novelty": 0.4, "alert": False, "out_of_range": 0.0, "parents": [],
        "missing_parents": 0, "by": "s", "by_pid": 1} | more), now)


def just_started(view):
    feed(view, 0, "live", "0-35")


def alerts_on_screen(view):
    feed(view, 0, "live", "4-43")
    feed(view, 1, "live", "4-43", alert=True, fraud=0.9, parents=[100])
    view.apply(c.OUTCOMES, pack({"tx_id": 101, "period": "4-43", "fraud": True}), time.time() * 1000)


def after_experiments(view):
    alerts_on_screen(view)
    now = time.time() * 1000
    view.apply(c.REJECTED, pack({"reason": "not valid JSON", "offset": 2, "at": now, "original": "{"}), now)
    feed(view, 3, "burst", "burst-1798478240")
    feed(view, 4, "bad-feed", "bad-feed-1798478240", out_of_range=0.5)


@pytest.mark.parametrize("state", [just_started, alerts_on_screen, after_experiments])
def test_the_page_draws_without_errors(state, monkeypatch):
    view = View()
    view.begin(0)
    view.set_waiting(0)
    state(view)
    monkeypatch.setattr(api, "view", view)
    client = TestClient(api.app)  # used without its context, so nothing looks for Kafka

    def get(url, timeout):
        r = client.get("/" + url.split("/", 3)[3])
        return SimpleNamespace(ok=r.is_success, status_code=r.status_code, json=r.json)

    monkeypatch.setattr(requests, "get", get)
    page = testing.AppTest.from_file(str(PAGE), default_timeout=30).run()
    assert not page.exception, [e.message for e in page.exception]
    assert bool(page.warning) == (state is after_experiments)  # only the feed alarm
    assert any("Now sending period" in x.value for x in page.caption)
