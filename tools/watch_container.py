"""Follow the stream from outside for a while, disturb it, and check that it keeps its promises.

    python tools/watch_container.py http://localhost:8000 results/small_container.json
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

URL = sys.argv[1].rstrip("/")
START = time.time()


def call(path: str, method: str = "GET") -> dict:
    with urllib.request.urlopen(urllib.request.Request(URL + path, method=method), timeout=30) as r:
        return json.loads(r.read())


def wait(what: str, ready, limit: float) -> dict:
    t, s = time.time(), None
    while time.time() - t < limit:
        try:
            s = call("/stats")
            if ready(s):
                print(f"{time.time() - START:6.0f} s  {what} ({time.time() - t:.0f} s)", flush=True)
                return s
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(1)
    sys.exit(f"not within {limit} s: {what}. Last: {s}")


def main() -> None:
    out = {}
    wait("first score", lambda s: s["scored"] > 0, 120)
    out["first_score_after_s"] = round(time.time() - START)
    wait("caught up with the clock", lambda s: s["waiting"] < 10 and s["delay_payments"] > 5, 300)
    out["caught_up_after_s"] = round(time.time() - START)
    time.sleep(65)  # /stats covers the last minute, so nothing from the start is in it
    s = call("/stats")
    out["steady"] = {k: s[k] for k in ("per_second", "delay_ms", "delay_under_1s", "delay_payments")}
    print("steady", out["steady"], flush=True)
    for b in call("/timeline"):  # the start is in here, and any later stall would be too
        print(f"  {time.time() - b['at']:4.0f} s ago  median {b['median']}  p95 {b['p95']}  waiting {b['waiting']}")
    for what, limit in (("crash", 90), ("burst", 180), ("broken-message", 60), ("bad-feed", 120)):
        before, t = call("/stats"), time.time()
        call(f"/experiments/{what}", "POST")
        time.sleep(3)
        extra = {"burst": 1000, "bad-feed": 300}.get(what, 5)
        crashes = int(what == "crash")  # a crash only counts when another scorer has taken over
        s = wait(f"{what}: recovered", lambda s, b=before, e=extra, k=crashes: s["scored"] >= b["scored"] + e
                 and s["waiting"] < 10 and s["takeovers"] >= b["takeovers"] + k, limit)
        out[what] = {"recovered_after_s": round(time.time() - t), "skipped": s["skipped"],
                     "answered_twice": s["answered_twice"], "rejected": s["rejected"]}
    events = [e["text"] for e in call("/events")["events"]]
    out["events"] = events
    s = call("/stats")
    if len(sys.argv) > 2:
        Path(sys.argv[2]).parent.mkdir(exist_ok=True)
        Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    kept = (s["skipped"], s["answered_twice"], s["rejected"]) == (0, 0, 3)
    if out["steady"]["delay_under_1s"] < 0.99:
        sys.exit("scoring takes longer than a second")
    if not kept or not any("feed alarm:" in e for e in events):
        sys.exit("a promise was broken")


if __name__ == "__main__":
    main()
