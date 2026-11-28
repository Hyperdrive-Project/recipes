"""Check a local launch port or a host-network container’s own inference endpoint."""
import json
import os
from pathlib import Path
import socket
import sys
import urllib.request


def owns_listener(port):
    sockets = set()
    tcp = Path("/proc/net/tcp")
    if not tcp.exists():
        return False
    for row in tcp.read_text().splitlines()[1:]:
        fields = row.split()
        address, local_port = fields[1].split(":")
        if fields[3] == "0A" and address in {"00000000", "0100007F"} and int(local_port, 16) == port:
            sockets.add(f"socket:[{fields[9]}]")
    if not sockets:
        return False
    for link in Path("/proc").glob("[0-9]*/fd/*"):
        try:
            if os.readlink(link) in sockets:
                return True
        except (FileNotFoundError, PermissionError):
            continue
    return False


def ready(port, expected_model):
    if not owns_listener(port):
        return False
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as response:
            models = json.load(response)["data"]
        return any(model["id"] == expected_model for model in models)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def check_port_available(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError as error:
            raise SystemExit(f"Cannot start a new server on 127.0.0.1:{port}: {error}") from error


if __name__ == "__main__":
    port = int(sys.argv[2])
    if sys.argv[1] == "available":
        check_port_available(port)
    elif sys.argv[1] == "ready":
        sys.exit(0 if ready(port, sys.argv[3]) else 1)
    else:
        sys.exit("usage: check_endpoint.py available PORT | ready PORT MODEL")
