"""The HTTP side: what the stream is doing now, and four ways to disturb it."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Literal

from confluent_kafka import Producer
from fastapi import FastAPI, HTTPException, Query

from . import config as c
from .messages import pack
from .producer import create_topics
from .view import View, follow, watch_lag

view = View()
stop = threading.Event()
COOLDOWN = {"burst": 60, "bad-feed": 90, "broken-message": 10, "crash": 45}
TEXT = {"burst": "1,000 payments sent at once", "bad-feed": "300 payments sent with their columns shifted by one",
        "broken-message": "three unreadable messages sent", "crash": "scorer killed in the middle of its work"}
last_run: dict[str, float] = {}
control: Producer | None = None


def or_die(job) -> None:
    """A reader that stopped would leave a page that looks fine and never changes. Better to be started again."""
    try:
        job(view, stop)
    except Exception:
        logging.getLogger("api").exception("%s stopped", job.__name__)
        os._exit(1)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global control
    create_topics()
    control = Producer(c.kafka(**{"client.id": "api"}))
    for job in (follow, watch_lag):
        threading.Thread(target=or_die, args=(job,), daemon=True).start()
    yield
    stop.set()


app = FastAPI(title="Fraud stream", lifespan=lifespan,
              description="Bitcoin payments scored for fraud as they arrive on a Kafka topic.")


@app.get("/")
def home() -> dict:
    return {"what": app.description, "docs": "/docs"}


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True}


@app.get("/stats")
def stats() -> dict:
    """Speed, delay and backlog. ``delay_ms`` runs from the payment being sent to its result being readable,
    over the last minute; ``/timeline`` has the last ten."""
    return view.stats()


@app.get("/timeline")
def timeline() -> list[dict]:
    """The last ten minutes in steps of five seconds."""
    return view.timeline()


@app.get("/alerts")
def alerts(limit: int = Query(25, ge=1, le=200)) -> list[dict]:
    """The latest alerts, newest first. ``truth`` stays empty until the outcome of the payment is known."""
    return view.recent_alerts(limit)


@app.get("/payments/{tx_id}")
def payment(tx_id: int) -> dict:
    """One payment and the earlier payments its money came through."""
    p = view.payment(tx_id)
    if p is None:
        raise HTTPException(404, "This payment has not been seen recently.")
    return p


@app.get("/quality")
def quality() -> dict:
    """How right the alerts were, for payments whose outcome has arrived since the stream last started."""
    return view.live_quality()


@app.get("/events")
def events() -> dict:
    return {"events": list(view.events), "rejected": list(view.rejected)[:10]}


@app.get("/model")
def model() -> dict:
    """How the models did on the 15 periods they were not trained on, measured before deployment."""
    return json.loads((c.MODELS / "meta.json").read_text())


@app.post("/experiments/{what}", status_code=202)
def experiment(what: Literal["burst", "bad-feed", "broken-message", "crash"]) -> dict:
    """Disturb the stream. Shared by everyone, so each one can only be started once in a while."""
    wait = last_run.get(what, 0) + COOLDOWN[what] - time.time()
    if wait > 0:
        raise HTTPException(429, f"Just started by someone. Possible again in {int(wait) + 1} s.")
    last_run[what] = time.time()
    control.produce(c.CONTROL, pack({"do": what}))
    if control.flush(5):
        raise HTTPException(503, "The broker did not answer.")
    view.note(TEXT[what])
    return {"started": what}
