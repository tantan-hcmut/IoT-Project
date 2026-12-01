import statistics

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
