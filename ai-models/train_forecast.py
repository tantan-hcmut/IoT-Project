"""Fit a one-hour no-irrigation forecast from a single station's gateway CSV."""

import argparse
import csv
from pathlib import Path
import numpy as np

HORIZON = 3600
MAX_SAMPLE_GAP = 60
TARGET_TOLERANCE = 30


def pairs(path):
    with path.open(encoding="utf-8-sig") as f:
        rows = sorted(csv.DictReader(f), key=lambda row: float(row["ts"]))
    times = np.array([float(r["ts"]) for r in rows])
    if len(times) < 2:
        raise ValueError("Chưa đủ dữ liệu.")
    # A missing minute or a pump run breaks the observed no-irrigation window.
    breaks = np.cumsum(
        [
            int(
                bool(int(r["pump"]))
                or (i > 0 and times[i] - times[i - 1] > MAX_SAMPLE_GAP)
            )
            for i, r in enumerate(rows)
        ]
    )
    x = []
    y = []
    ts = []
    for i, r in enumerate(rows):
        if not all(r.get(k) for k in ("soil", "temp", "air")) or int(r["pump"]):
            continue
        j = int(times.searchsorted(times[i] + HORIZON))
        if (
            j >= len(rows)
            or times[j] - times[i] - HORIZON > TARGET_TOLERANCE
            or breaks[j] != breaks[i]
            or not rows[j].get("soil")
        ):
            continue
        v = [
            1.0,
            float(r["soil"]),
            float(r["temp"]),
            float(r["air"]),
            float(rows[j]["soil"]),
        ]
        if not np.isfinite(v).all():
            continue
        x.append(v[:4])
        y.append(v[-1])
        ts.append(times[i])
    return np.array(x), np.array(y), np.array(ts)


def train(source, header):
    x, y, t = pairs(source)
    if len(t) < 100 or t[-1] - t[0] < 24 * HORIZON:
        raise ValueError(
            "Cần ít nhất 24 giờ có cặp đo hợp lệ; hãy thu qua nhiều chu kỳ khô và tưới."
        )
    split = t[int(0.8 * len(t))]
    train = t + HORIZON + TARGET_TOLERANCE < split
    test = t >= split
    if train.sum() < 40 or test.sum() < 20:
        raise ValueError("Không đủ cặp độc lập theo thời gian.")
    weights = np.linalg.lstsq(x[train], y[train], rcond=None)[0]
    pred = np.clip(x[test] @ weights, 0, 100)
    mae = np.abs(pred - y[test]).mean()
    baseline = np.abs(x[test, 1] - y[test]).mean()
    print(
        f"train={train.sum()} test={test.sum()} MAE={mae:.3f} baseline={baseline:.3f} percentage points"
    )
    if mae >= baseline:
        raise ValueError(
            "Mô hình chưa vượt dự báo giữ nguyên số đo. Giữ bản firmware hiện tại."
        )
    coeff = ", ".join(f"{v:.10e}f" for v in weights)
    out = (
        "#pragma once\nnamespace Fitted { constexpr float weights[4] = {"
        + coeff
        + "}; }\n"
    )
    tmp = header.with_suffix(".tmp")
    tmp.write_text(out, encoding="ascii")
    tmp.replace(header)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument(
        "--header",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "firmware/include/fitted.hpp",
    )
    args = parser.parse_args()
    try:
        train(args.csv, args.header)
    except ValueError as exc:
        parser.exit(2, str(exc) + "\n")
