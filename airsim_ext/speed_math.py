"""Speed from successive positions, without dividing by zero or hiding bad samples."""
import numpy as np


def step_speeds(t, xy):
    """Speeds between consecutive rows and a list of rejected intervals.

    An interval is valid if both rows are finite and dt > 0. Rejected intervals are NaN in the
    result and listed with the 0-based index of their second row, so nothing disappears silently.
    """
    t, p = np.asarray(t, dtype=float), np.asarray(xy, dtype=float)
    if p.ndim == 1:
        p = p[:, None]
    if len(t) != len(p):
        raise ValueError(f"{len(t)} times but {len(p)} positions")
    v, bad = np.full(max(len(t) - 1, 0), np.nan), []
    for i in range(1, len(t)):
        dt = t[i] - t[i - 1]
        if not (np.isfinite(t[i]) and np.isfinite(t[i - 1]) and np.isfinite(p[i]).all() and np.isfinite(p[i - 1]).all()):
            why = "non-finite value"
        elif dt == 0:
            why = "repeated time stamp"
        elif dt < 0:
            why = "time runs backwards"
        else:
            v[i - 1] = float(np.linalg.norm(p[i] - p[i - 1]) / dt)
            continue
        bad.append({"row": i, "t_previous": float(t[i - 1]), "t": float(t[i]), "moved_m": float(np.linalg.norm(p[i] - p[i - 1])), "reason": why})
    return v, bad


def median_speed(v):
    """Median of the valid intervals, None if there is none."""
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    return float(np.median(v)) if len(v) else None
