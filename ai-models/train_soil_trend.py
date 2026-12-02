"""Train a scale-independent one-hour ADC forecast on EcoIrrigate."""
import argparse
import csv
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np


def examples(series):
    for timestamp, current in sorted(series.items()):
        try:
            differences = [
                current - series[timestamp - timedelta(minutes=minutes)]
                for minutes in (60, 30, 15)
            ]
            target = series[timestamp + timedelta(hours=1)] - current
        except KeyError:
            continue
        if np.isfinite([*differences, target]).all():
            yield timestamp, differences, target


def train(source):
    farms = defaultdict(dict)
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            timestamp = datetime.fromisoformat(row["Timestamp"])
            farms[row["Farm_ID"]][timestamp] = float(row["Raw_Capacitive_ADC"])

    training = []
    held_out = {}
    # Split both farms on the same date and purge overlapping forecast horizons.
    times = sorted(set().union(*(series.keys() for series in farms.values())))
    cutoff = times[len(times) * 4 // 5]
    for farm, series in farms.items():
        held_out[farm] = []
        for timestamp, x, y in examples(series):
            if timestamp + timedelta(hours=1) < cutoff:
                training.append((x, y))
            elif timestamp >= cutoff:
                held_out[farm].append((x, y))
    x, y = zip(*training)
    weights = np.linalg.lstsq(x, y, rcond=None)[0]
    for farm, rows in held_out.items():
        x, y = zip(*rows)
        error = np.mean(np.abs(np.asarray(x) @ weights - y))
        baseline = np.mean(np.abs(y))
        print(f"{farm}: n={len(y)} MAE={error:.3f} persistence={baseline:.3f} ADC")
        if error >= baseline:
            raise ValueError(f"No improvement on {farm}")
    return weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--header", type=Path)
    args = parser.parse_args()
    weights = train(args.csv)
    print("Lag coefficients (60, 30, 15 min):", weights)
    if args.header:
        coefficients = ", ".join(f"{value:.10e}f" for value in weights)
        args.header.write_text(
            "#pragma once\nnamespace SoilTrend { constexpr float weights[3] = {"
            + coefficients + "}; }\n", encoding="ascii"
        )
