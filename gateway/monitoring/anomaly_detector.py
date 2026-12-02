import json
import statistics
from pathlib import Path

MODEL_WINDOW = 90
MODEL_WARMUP = 24
CHANNELS = ("soil", "temp", "air")


def anomaly(previous, sample, channels=CHANNELS):
    if any(sample.get(k) is None for k in channels):
        return "Thiếu số đo cảm biến"
    if len(previous) < MODEL_WARMUP:
        return None
    for index, (key, minimum, label) in enumerate(
        zip(CHANNELS, (2.0, 0.6, 2.0), ("Ẩm đất", "Nhiệt độ", "Ẩm không khí"))
    ):
        if key not in channels:
            continue
        values = [r[index] for r in previous if r[index] is not None]
        if len(values) < MODEL_WARMUP:
            continue
        median = statistics.median(values)
        scale = max(
            minimum, 1.4826 * statistics.median(abs(x - median) for x in values)
        )
        if abs(sample[key] - median) > 4 * scale:
            return f"{label} thay đổi bất thường"
    return None


with Path(__file__).with_name("intel_anomaly.json").open(encoding="ascii") as stream:
    CLIMATE_MODEL = json.load(stream)


def station_anomaly(previous, sample, timestamp):
    if any(sample.get(key) is None for key in CHANNELS):
        return "Thiếu số đo cảm biến"
    recent = previous[:3]
    if len(recent) == 3 and timestamp > recent[0][3] and timestamp - recent[-1][3] <= 120:
        if all(row[1] is not None and row[2] is not None for row in recent):
            temp, air = (
                sample[key] - statistics.median(row[column] for row in recent) - center
                for key, column, center in zip(("temp", "air"), (1, 2), CLIMATE_MODEL["center"])
            )
            q = CLIMATE_MODEL["precision"]
            score = temp * (q[0][0] * temp + q[0][1] * air) + air * (q[1][0] * temp + q[1][1] * air)
            if score > CLIMATE_MODEL["cutoff"]:
                return "Nhiệt độ hoặc độ ẩm không khí thay đổi bất thường"
    return anomaly(previous, sample, ("soil",))
