"""Fit a bivariate detector to changes in Intel Lab temperature and humidity."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np


def residuals(source):
    stations = {}
    with gzip.open(source, "rt") as stream:
        for line in stream:
            parts = line.split()
            if len(parts) != 8:
                continue
            try:
                sensor = int(parts[3])
                temperature, humidity = map(float, parts[4:6])
            except ValueError:
                continue
            if 1 <= sensor <= 54 and -10 <= temperature <= 60 and 0 <= humidity <= 100:
                stations.setdefault(sensor, []).append((parts[0]+"T"+parts[1], temperature, humidity))
    training, testing = [], []
    for rows in stations.values():
        rows.sort()
        times = np.array([r[0] for r in rows], dtype="datetime64[ms]")
        values = np.array([r[1:] for r in rows])
        # Compare to the preceding three readings within a continuous two-minute window.
        windows = np.lib.stride_tricks.sliding_window_view(values, 3, axis=0)
        delta = values[3:] - np.median(windows[:-1], axis=2)
        valid = (times[3:] - times[:-3] <= np.timedelta64(120, "s"))
        valid &= (np.diff(times)[2:] > np.timedelta64(0, "ms"))
        training.append(delta[valid & (times[3:] < np.datetime64("2004-03-20"))])
        testing.append(delta[valid & (times[:-3] >= np.datetime64("2004-03-20"))])
    return np.concatenate(training), np.concatenate(testing)


def train(source, destination):
    training, test = residuals(source)
    center = np.median(training, axis=0)
    centered = training - center
    bound = np.quantile(np.abs(centered), 0.99, axis=0)
    precision = np.linalg.inv(np.cov(np.clip(centered, -bound, bound).T))
    def scores(rows):
        delta = rows - center
        return np.einsum("ij,jk,ik->i", delta, precision, delta)
    cutoff = float(np.quantile(scores(training), .995))
    print(f"train={len(training)} test={len(test)} original flagged={np.mean(scores(test)>cutoff):.3%}")
    for offset in ((2, 0), (0, 5)):
        print(f"Injected {offset}: detection={np.mean(scores(test+offset)>cutoff):.3%}")
    destination.write_text(json.dumps(dict(center=center.tolist(), precision=precision.tolist(), cutoff=cutoff), indent=2)+"\n", encoding="ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    train(args.source, args.destination)
