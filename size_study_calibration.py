"""Select and fit a calibrator on the project's separate calibration matches."""

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold


LOG_EPS = 1e-6
FOLD_SEED = 5118
BOOTSTRAP_SEED = 4900
BOOTSTRAP_REPLICATES = 1000


def _log_odds(probabilities):
    p = np.clip(probabilities, LOG_EPS, 1 - LOG_EPS)
    return (np.log(p) - np.log1p(-p)).reshape(-1, 1)


def _fit_platt(probabilities, goals):
    model = LogisticRegression(C=np.inf, solver="lbfgs", tol=1e-10, max_iter=300)
    model.fit(_log_odds(probabilities), goals)
    return lambda p: model.predict_proba(_log_odds(p))[:, 1]


def _fit_isotonic(probabilities, goals):
    model = IsotonicRegression(out_of_bounds="clip").fit(probabilities, goals)
    return model.predict


def _shot_losses(probabilities, goals):
    p = np.clip(probabilities, LOG_EPS, 1 - LOG_EPS)
    return np.where(goals == 1, -np.log(p), -np.log1p(-p))


def fit_calibrator(cal_probs, cal_y, cal_match_ids):
    """Return the chosen full-calibration prediction function and OOF selection scores.

    Positive improvement means isotonic attained lower per-shot log loss than
    Platt. Both predictors see the same five whole-match folds and both losses
    see the same bootstrap match draws. Endpoint clipping is used for logarithms.
    """
    p = np.asarray(cal_probs, dtype=float)
    y = np.asarray(cal_y)
    match_ids = np.asarray(cal_match_ids)
    if p.ndim != 1 or p.shape != y.shape or p.shape != match_ids.shape:
        raise ValueError("Calibration probabilities, outcomes, and match IDs must be aligned vectors")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Calibration probabilities must be finite and in [0, 1]")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Calibration outcomes must be binary")

    matches, group = np.unique(match_ids, return_inverse=True)
    splitter = GroupKFold(n_splits=5, shuffle=True, random_state=FOLD_SEED)
    platt_oof = np.empty_like(p)
    isotonic_oof = np.empty_like(p)
    for fit, held in splitter.split(p, y, groups=group):
        if np.unique(y[fit]).size < 2:
            raise ValueError("Each calibration training fold needs both goals and non-goals")
        platt_oof[held] = _fit_platt(p[fit], y[fit])(p[held])
        isotonic_oof[held] = _fit_isotonic(p[fit], y[fit])(p[held])

    platt_losses = _shot_losses(platt_oof, y)
    isotonic_losses = _shot_losses(isotonic_oof, y)
    difference = platt_losses - isotonic_losses
    improvement = difference.mean()
    match_difference = np.bincount(group, weights=difference)
    match_shots = np.bincount(group)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(len(matches), size=(BOOTSTRAP_REPLICATES, len(matches)))
    boot_difference = match_difference[draws].sum(axis=1) / match_shots[draws].sum(axis=1)
    standard_error = boot_difference.std(ddof=1)

    use_isotonic = improvement > standard_error
    predict = _fit_isotonic(p, y) if use_isotonic else _fit_platt(p, y)
    return predict, {
        "calibrator": "isotonic" if use_isotonic else "platt",
        "platt_oof_log_loss": float(platt_losses.mean()),
        "isotonic_oof_log_loss": float(isotonic_losses.mean()),
        "isotonic_improvement": float(improvement),
        "improvement_se": float(standard_error),
    }
