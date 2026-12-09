"""D2 extension (Vrisha): account-similarity features for the behavioral scorer.

Mimic bots (subtle, llm, half of mixed) replay a real user's plays shifted by whole weeks, so a
bot's track set overlaps its template's. This adds, per account-month, label-free features built
from everyone's plays in the same month:

- max_jaccard:        Jaccard overlap of its distinct tracks with the most similar other account
- max_containment:    share of its distinct tracks that another account also played (max over accounts)
- partner_share_gap:  its top-artist share minus its most similar partner's

The pair is symmetric (the real template looks as similar to the bot as the bot to the template),
so the share gap is what can tell them apart: the bot's campaign artist raises its concentration.

CAVEAT: this exploits how the benchmark builds bots (copying real users). Real fraud may not do
that. Report it as "works because the injector copies users", not as a general detector gain.

Run from the repo root:
    .venv/bin/python -m fakeplays.d2_similarity --levels subtle llm mixed --seeds 3 \
        --csv out/vrisha_d2_sim.csv 2>&1 | tee out/vrisha_d2_sim.log
All detector.py options work (--bert, --spread-tracks, --share-quantile ...).

Importing this module changes nothing; ``install()`` swaps the extended features into
``fakeplays.detector`` for the rest of the process, so only the command above uses them.
"""

import numpy as np
import pandas as pd
from scipy import sparse

from . import detector as D

BASE = list(D.BEHAVIOR_FEATURES)
NEW = ["max_jaccard", "max_containment", "partner_share_gap"]
MIN_TRACKS = 5  # accounts with fewer distinct tracks get similarity 0 (tiny sets match anything)
_orig_behavior_features = D.behavior_features


def similarity_features(labeled, base):
    """One row per (user_id, month) with the NEW features. ``base`` is the original feature table."""
    df = labeled[["user_id", "ts", "artist", "track"]].copy()
    df["month"] = df["ts"].dt.strftime("%Y-%m")
    df["tk"] = df["artist"].fillna("") + "\x1f" + df["track"].fillna("")
    out = []
    for month, g in df.groupby("month"):
        acct, a_idx = np.unique(g["user_id"].to_numpy(), return_inverse=True)
        _, t_idx = np.unique(g["tk"].to_numpy(), return_inverse=True)
        A = sparse.csr_matrix((np.ones(len(g)), (a_idx, t_idx)))
        A.data[:] = 1.0  # duplicate plays were summed; make it binary
        inter = (A @ A.T).toarray()
        np.fill_diagonal(inter, 0)
        n = np.asarray(A.sum(axis=1)).ravel()
        union = n[:, None] + n[None, :] - inter
        jac = inter / np.maximum(union, 1)
        cont = inter / np.maximum(n[:, None], 1)
        small = n < MIN_TRACKS
        for m in (jac, cont):
            m[small, :] = 0
            m[:, small] = 0
        partner = jac.argmax(axis=1)
        idx = pd.MultiIndex.from_arrays([acct, [month] * len(acct)], names=["user_id", "month"])
        top = base["top_artist_share"].reindex(idx).to_numpy()
        gap = np.where(jac.max(axis=1) > 0, top - top[partner], 0.0)
        out.append(pd.DataFrame({"max_jaccard": jac.max(axis=1), "max_containment": cont.max(axis=1),
                                 "partner_share_gap": gap}, index=idx))
    return pd.concat(out)


def behavior_features(labeled):
    """detector.behavior_features plus the similarity features."""
    D.BEHAVIOR_FEATURES = BASE  # the original selects its columns from this list
    base = _orig_behavior_features(labeled)
    D.BEHAVIOR_FEATURES = BASE + NEW
    sim = similarity_features(labeled, base)
    return base.join(sim).fillna(0.0)[BASE + NEW]


def install():
    """Make fakeplays.detector use the extended behavioral features (process-wide)."""
    D.behavior_features = behavior_features
    D.BEHAVIOR_FEATURES = BASE + NEW


if __name__ == "__main__":
    install()
    D.main()
