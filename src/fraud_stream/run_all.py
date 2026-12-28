"""Run the whole stream in one container: broker, producer, scorer and API.

For a free host that allows a single small container. With docker compose each of these is its own container.
"""

from __future__ import annotations

import logging
import os
import signal
import socket
import subprocess
import sys
import time

log = logging.getLogger("run_all")


def port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    commands = {
        "api": [sys.executable, "-m", "uvicorn", "fraud_stream.api:app", "--host", "0.0.0.0",
                "--port", os.environ.get("PORT", "8000"), "--log-level", "warning"],
        "scorer": [sys.executable, "-m", "fraud_stream.scorer"],
        "producer": [sys.executable, "-m", "fraud_stream.producer"],
    }
    running: dict[str, subprocess.Popen] = {}

    def stop(*_) -> None:
        for p in running.values():
            p.terminate()
        sys.exit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    if broker := os.environ.get("BROKER_COMMAND"):
        running["broker"] = subprocess.Popen(broker.split())
        t = time.time()
        while not port_open(9092):
            if running["broker"].poll() is not None or time.time() - t > 180:
                sys.exit("the broker did not start")
            time.sleep(0.2)
        log.info("broker ready after %.1f s", time.time() - t)
    for name, command in commands.items():
        running[name] = subprocess.Popen(command)
    while True:
        for name, p in running.items():
            if p.poll() is not None:
                if name == "broker":  # its data is gone with it: let the host restart the container
                    log.error("broker stopped with code %s", p.returncode)
                    stop()
                log.warning("%s stopped with code %s, starting it again", name, p.returncode)
                running[name] = subprocess.Popen(commands[name])
        time.sleep(0.2)


if __name__ == "__main__":
    main()
