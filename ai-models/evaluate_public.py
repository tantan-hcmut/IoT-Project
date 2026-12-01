"""Evaluate public-data baselines without exporting hardware coefficients."""
import argparse
from collections import defaultdict, deque
import csv
from datetime import datetime, timedelta
import gzip
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gateway.monitoring.anomaly_detector import MODEL_WINDOW, MODEL_WARMUP, anomaly


def evaluate_forecast(source):
    farms = defaultdict(dict)
    with source.open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            ts = datetime.fromisoformat(row["Timestamp"])
            vwc = float(row["Volumetric_Moisture_Pct"])
            temp = float(row["Atm_Temperature_C"])
            if np.isfinite([vwc, temp]).all():
                farms[row["Farm_ID"]][ts] = (vwc, temp)
    hour = timedelta(hours=1)
    for farm, readings in sorted(farms.items()):
        times = sorted(ts for ts in readings if ts + hour in readings)
        if len(times) < 100:
            continue
        split = times[int(len(times) * .8)]
        x = np.array([[1, *readings[ts]] for ts in times])
        y = np.array([readings[ts + hour][0] for ts in times])
        train = np.array([ts + hour < split for ts in times])
        test = np.array([ts >= split for ts in times])
        weights = np.linalg.lstsq(x[train], y[train], rcond=None)[0]
        mae = np.abs(np.clip(x[test] @ weights, 0, 100) - y[test]).mean()
        baseline = np.abs(x[test, 1] - y[test]).mean()
        print(f"{farm}: train={train.sum()} test={test.sum()} MAE={mae:.4f} persistence={baseline:.4f} VWC pp")


def evaluate_anomaly(source, limit=100_000):
    history = defaultdict(lambda: deque(maxlen=MODEL_WINDOW))
    seen = flagged = injected_seen = detected = 0
    opener = gzip.open if source.suffix == ".gz" else open
    with opener(source, "rt", encoding="ascii", errors="replace") as stream:
        for line in stream:
            fields = line.split()
            if len(fields) != 8:
                continue
            try:
                mote = int(fields[3])
                temp, air = map(float, fields[4:6])
            except ValueError:
                continue
            if not (1 <= mote <= 54 and -10 <= temp <= 60 and 0 <= air <= 100):
                continue
            window = history[mote]
            if len(window) >= MODEL_WARMUP:
                sample = {"temp": temp, "air": air}
                flagged += anomaly(window, sample, ("temp", "air")) is not None
                seen += 1
                if seen % 20 == 0:
                    faulty = {**sample, "temp": temp + 10}
                    detected += anomaly(window, faulty, ("temp", "air")) is not None
                    injected_seen += 1
            window.append((None, temp, air))
            if seen >= limit:
                break
    if not injected_seen:
        raise ValueError("Insufficient valid Intel Lab readings")
    print(f"readings={seen} original_flag_rate={flagged / seen:.2%} injected_temp_plus_10C_recall={detected / injected_seen:.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["forecast", "anomaly"])
    parser.add_argument("source", type=Path)
    parser.add_argument("--limit", type=int, default=100_000)
    args = parser.parse_args()
    if args.task == "forecast":
        evaluate_forecast(args.source)
    else:
        evaluate_anomaly(args.source, args.limit)
