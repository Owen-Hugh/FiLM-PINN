import numpy as np


def relative_l2(prediction, reference):
    pred = np.asarray(prediction)
    ref = np.asarray(reference)
    if pred.shape != ref.shape or not np.isfinite(pred).all() or not np.isfinite(ref).all():
        raise ValueError("Field shape or finite-value check failed")
    denominator = np.linalg.norm(ref)
    if denominator == 0:
        return 0.0 if np.linalg.norm(pred) == 0 else float("inf")
    return float(np.linalg.norm(pred - ref) / denominator)


def geometry_error(prediction, reference):
    pred = np.asarray(prediction, dtype=float)
    ref = np.asarray(reference, dtype=float)
    if pred.shape != (5,) or ref.shape != (5,):
        raise ValueError("Expected five geometric parameters with angle in degrees")
    candidates = [pred, pred[[0, 1, 3, 2, 4]] + [0, 0, 0, 0, 90]]
    values = []
    for candidate in candidates:
        center = np.linalg.norm(candidate[:2] - ref[:2]) / np.hypot(.5, .5)
        shape = np.linalg.norm(candidate[2:4] - ref[2:4]) / np.hypot(.25, .25)
        angle = ((candidate[4] - ref[4] + 90) % 180 - 90) / 180
        values.append(np.sqrt(center**2 + shape**2 + angle**2))
    return float(min(values))
