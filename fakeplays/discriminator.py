"""Benchmark-validity check: can injected plays be told from real ones on low-level features?

This is defense 1 of the evaluation plan (§3.1). If a plain classifier separates injected from
real plays almost perfectly, the injector has a fingerprint and any detector result on that
level proves little. The useful outcome is a gradient: near-perfect on ``crude``, clearly
imperfect on ``subtle``.

Users are split, not plays: every play of a given account is either in train or in test, so the
classifier cannot score well by memorizing one bot's id-specific pattern.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupShuffleSplit

FEATURES = ["hour", "weekday", "log_gap_prev", "log_gap_next", "log_user_daily_rate",
            "user_artist_share", "log_track_count"]


def features(labeled):
    """Per-play features computed only from timing and play counts, never from labels or ids."""
    df = labeled.sort_values(["user_id", "ts"])
    by_user = df.groupby("user_id")["ts"]
    gap_prev = by_user.diff().dt.total_seconds()
    gap_next = -by_user.diff(-1).dt.total_seconds()
    days = df.groupby("user_id")["ts"].transform(lambda t: t.dt.floor("D").nunique())
    plays = df.groupby("user_id")["ts"].transform("size")
    artist_plays = df.groupby(["user_id", "artist"])["ts"].transform("size")
    track_plays = df.groupby(["artist", "track"])["ts"].transform("size")
    out = pd.DataFrame({
        "hour": df["ts"].dt.hour,
        "weekday": df["ts"].dt.day_of_week,
        "log_gap_prev": np.log1p(gap_prev.fillna(-1).clip(lower=0)),  # first play of a user: 0
        "log_gap_next": np.log1p(gap_next.fillna(-1).clip(lower=0)),
        "log_user_daily_rate": np.log1p(plays / days),
        "user_artist_share": artist_plays / plays,
        "log_track_count": np.log1p(track_plays),
    }, index=df.index)
    return out.loc[labeled.index]


def recall_at_fpr(y, score, fpr_target):
    fpr, tpr, _ = roc_curve(y, score)
    return float(tpr[fpr <= fpr_target].max())


def discriminate(labeled, seed=0, test_size=0.3, columns=None, X=None):
    """Train on some users, test on the rest; return the held-out separability scores.

    ``columns`` limits the classifier to a subset of ``FEATURES`` (one feature alone measures how
    much that feature leaks); the user split does not depend on it. ``X`` reuses features already
    computed with ``features(labeled)``.
    """
    y = labeled["is_injected"].to_numpy()
    if y.all() or not y.any():
        raise ValueError("need both real and injected plays")
    X = features(labeled) if X is None else X
    if columns is not None:
        X = X[list(columns)]
    split = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train, test = next(split.split(X, y, groups=labeled["user_id"]))
    if not (y[test].any() and (~y[test]).any()):
        raise ValueError("test users hold only one class; use more campaigns or another seed")
    model = HistGradientBoostingClassifier(random_state=seed, class_weight="balanced")
    model.fit(X.iloc[train], y[train])
    score = model.predict_proba(X.iloc[test])[:, 1]
    return {"test_plays": len(test), "test_injected": int(y[test].sum()),
            "average_precision": average_precision_score(y[test], score),
            "roc_auc": roc_auc_score(y[test], score),
            "recall_at_1pct_fpr": recall_at_fpr(y[test], score, 0.01)}
