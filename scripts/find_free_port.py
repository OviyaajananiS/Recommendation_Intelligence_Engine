#!/usr/bin/env python3
"""Return the first port without a Linux TCP listener at or above a start."""

from __future__ import annotations

import sys
from pathlib import Path


def listening_ports() -> set[int]:
    ports: set[int] = set()
    for table in (Path("/proc/net/tcp"), Path("/proc/net/tcp6")):
        try:
            rows = table.read_text(encoding="utf-8").splitlines()[1:]
        except OSError:
            continue
        for row in rows:
            fields = row.split()
            if len(fields) >= 4 and fields[3] == "0A":
                ports.add(int(fields[1].rsplit(":", 1)[1], 16))
    return ports


def find_free_port(start: int, attempts: int = 100) -> int:
    if not 1 <= start <= 65535:
        raise ValueError("port must be between 1 and 65535")
    occupied = listening_ports()
    for port in range(start, min(start + attempts, 65536)):
        if port not in occupied:
            return port
    raise RuntimeError(f"no free TCP port found from {start}")


if __name__ == "__main__":
    print(find_free_port(int(sys.argv[1]) if len(sys.argv) > 1 else 8550))
