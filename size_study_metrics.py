"""Score fixed development shots and resample whole matches for paired intervals."""

import numpy as np
from scipy.special import expit, logit


METRICS = ("ece", "intercept", "slope", "log_loss", "brier")


def _calibration_line(x, y, weights, start):
    """Weighted, unpenalized logistic regression of the outcome on forecast log odds."""
    intercept, slope = start
    positive_weight = weights > 0
    goals = x[positive_weight & (y == 1)]
    misses = x[positive_weight & (y == 0)]
    # A constant logit or (quasi-)separation precludes a unique finite MLE.
    if (not len(goals) or not len(misses) or goals.min() >= misses.max()
            or misses.min() >= goals.max()):
        return np.nan, np.nan
    low, high = min(goals.min(), misses.min()), max(goals.max(), misses.max())
    for _ in range(100):
        fitted = expit(intercept + slope * x)
        residual = weights * (y - fitted)
        curvature = weights * fitted * (1.0 - fitted)
        h00 = curvature.sum()
        h01 = np.dot(curvature, x)
        h11 = np.dot(curvature * x, x)
        determinant = h00 * h11 - h01 * h01
        if determinant <= np.finfo(float).eps * h00 * h11:
            return np.nan, np.nan
        s0, s1 = residual.sum(), np.dot(residual, x)
        da = (h11 * s0 - h01 * s1) / determinant
        db = (h00 * s1 - h01 * s0) / determinant
        # Bound the change in linear predictor for extreme starting forecasts.
        step = max(1.0, abs(da + db * low) / 2, abs(da + db * high) / 2)
        intercept += da / step
        slope += db / step
        if max(abs(da), abs(db)) < 1e-9:
            return intercept, slope
    return np.nan, np.nan


def _ece(sorted_error, shot_weights):
    """Rebuild 15 equal-count bins, allowing bootstrap copies across a bin edge."""
    counts = np.cumsum(shot_weights)
    total = counts[-1]
    bins = min(15, total)
    base, extra = divmod(total, bins)
    # Same sizes as np.array_split: assign one extra shot to each leading bin.
    k = np.arange(1, bins + 1)
    ends = k * base + np.minimum(k, extra)
    last = np.searchsorted(counts, ends, side="left")
    cum_error = np.cumsum(shot_weights * sorted_error)
    at_edge = cum_error[last] - (counts[last] - ends) * sorted_error[last]
    return np.abs(np.diff(at_edge, prepend=0.0)).sum() / total


class MatchBootstrap:
    """Keep the same match multiplicities across seeds, sizes, and calibration methods."""

    def __init__(self, match_ids, goals, replicates=1000, seed=5118):
        match_ids = np.asarray(match_ids)
        goals = np.asarray(goals)
        if (match_ids.ndim != 1 or goals.shape != match_ids.shape or not len(goals)
                or not np.isin(goals, [0, 1]).all()):
            raise ValueError("Each development shot needs a match and a binary goal label")
        if replicates < 1:
            raise ValueError("At least one bootstrap replicate is required")
        self.y = goals.astype(float)
        matches, self.match_index = np.unique(match_ids, return_inverse=True)
        n = len(matches)
        self.counts = np.random.default_rng(seed).multinomial(
            n, np.full(n, 1.0 / n), size=replicates
        )

    def score(self, probabilities):
        """Return point estimates and aligned replicate arrays, each keyed by METRICS."""
        p = np.asarray(probabilities, dtype=float)
        if (p.shape != self.y.shape or not np.isfinite(p).all()
                or np.any((p < 0) | (p > 1))):
            raise ValueError("Supply one finite probability in [0, 1] per development shot")
        order = np.argsort(p, kind="stable")
        y = self.y[order]
        error = p[order] - y
        x = logit(np.clip(p[order], 1e-6, 1 - 1e-6))
        match_index = self.match_index[order]
        # np.logaddexp is stable at both clipping endpoints.
        losses = np.logaddexp(0, np.where(y == 1, -x, x))
        square_errors = error ** 2

        def evaluate(weights, start):
            intercept, slope = _calibration_line(x, y, weights, start)
            return (_ece(error, weights), intercept, slope,
                    np.average(losses, weights=weights), np.average(square_errors, weights=weights))

        point = evaluate(np.ones(len(p), dtype=np.int64), (0.0, 1.0))
        start = point[1:3] if np.isfinite(point[1:3]).all() else (0.0, 1.0)
        samples = np.array([evaluate(count[match_index], start) for count in self.counts])
        return dict(zip(METRICS, point)), dict(zip(METRICS, samples.T))
