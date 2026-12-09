#!/usr/bin/env python3
"""Synthetic emergency-call history + candidate station sites for the ambulance-placement benchmark.

incidents: one row per call = (x, y, w): location in km on a 60 x 60 km city, severity weight w in {1,2,3}.
  85% of calls fall around 6 population hotspots (Gaussian, sigma 2-5 km, unequal weights), 15% are uniform
  background; severity is 1 (60%), 2 (30%) or 3 (10%).
sites: 32 candidate station locations with a build cost in [0.8, 1.4] (20 near hotspots, 12 anywhere).

All seeded, so files are reproducible. This is SIMULATED data: no public call log exists at this scale.
The point is the cost of scanning a call history this large on every evaluation.

Usage: python scripts/gen_ems_datasets.py [1kb 1mb 10mb 100mb 1gb]   (default: all sizes + sites)
"""
import os
import sys

import numpy as np
import polars as pl

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
CITY = 60.0
SIZES = {"1kb": 1_000, "1mb": 1_000_000, "10mb": 10_000_000, "100mb": 100_000_000, "1gb": 1_000_000_000}

_r = np.random.default_rng(7)
HOT = _r.uniform(8, CITY - 8, (6, 2))            # hotspot centres
SIG = _r.uniform(2.0, 5.0, 6)                    # hotspot spread (km)
PROB = np.array([0.30, 0.22, 0.17, 0.13, 0.10, 0.08])  # share of hotspot calls


def sites():
    r = np.random.default_rng(11)
    near = HOT[r.integers(0, 6, 20)] + r.normal(0, 3.0, (20, 2))
    anyw = r.uniform(0, CITY, (12, 2))
    xy = np.clip(np.vstack([near, anyw]), 0, CITY)
    cost = np.round(r.uniform(0.8, 1.4, 32), 2)
    return pl.DataFrame({"x": np.round(xy[:, 0], 2), "y": np.round(xy[:, 1], 2), "cost": cost})


def chunk(rng, n):
    hot = rng.random(n) < 0.85
    k = rng.choice(6, n, p=PROB)
    xy = np.where(hot[:, None], HOT[k] + rng.normal(0, 1, (n, 2)) * SIG[k][:, None], rng.uniform(0, CITY, (n, 2)))
    xy = np.round(np.clip(xy, 0, CITY), 2)
    w = rng.choice([1, 2, 3], n, p=[0.6, 0.3, 0.1])
    return pl.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "w": w})


def generate(label, target_bytes):
    rng = np.random.default_rng(2026)
    path = os.path.join(DATA, f"ems_{label}.csv")
    written, rows, header = 0, 0, True
    per_row = 14.0  # first guess; replaced by the observed bytes per row after chunk 1
    with open(path, "wb") as f:
        while True:
            n = min(2_000_000, int((target_bytes - written) / per_row))
            if rows == 0:
                n = max(n, 10)
            elif n < 1:
                break
            buf = chunk(rng, n).write_csv(include_header=header).encode()
            f.write(buf)
            written += len(buf)
            rows += n
            header = False
            per_row = written / rows
    print(f"{label:>6}: {written:>13,} bytes  {rows:>11,} incidents  -> {path}")


if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    sites().write_csv(os.path.join(DATA, "ems_sites.csv"))
    for label in (sys.argv[1:] or SIZES):
        generate(label, SIZES[label])
