"""D2+: a co-listening graph signal, and published graph / unsupervised baselines.

Bots of one campaign stream the same fake catalog, so in a month's account x track graph they form
a dense, cohesive block, however human each one's timing looks. This module measures that, using
every play of the month and no labels (as ``behavior_features`` does for track obscurity):

- ``colisten_features``, per account-month:
  - ``max_sim``, ``top5_sim``: IDF-weighted cosine similarity of the account's track vector to its
    nearest other accounts (shared rare tracks count, shared hits barely do).
  - ``log_neighbors``: log1p of how many accounts are at least ``SIM_EDGE`` similar.
  - ``cohesive_share``: share of the account's plays on tracks with at least 3 listeners whose
    listeners are, on average, ``COHESION`` similar to each other. Two listeners are not enough:
    a subtle bot and the real user it copies would make every track they share look cohesive.
  - ``rare_cohesion``: play-weighted mean listener cohesion over the account's tracks with 3 to
    ``MAX_RARE`` listeners.
- the **graph** scorer: gradient-boosted trees on those features, and two stacks on the same
  campaign-grouped folds as D2: behavioral + graph, and behavioral + textual + graph.

Baselines from the literature, both unsupervised:

- **FRAUDAR** (Hooi et al., KDD 2016): greedy peeling of the account x track graph with
  column weights 1/log(listeners + 5), so popular tracks count little; the densest prefix is a
  block. Run ``N_BLOCKS`` times, removing each block's accounts; an account's score is its block's
  density (0 outside every block).
- **Isolation Forest** on the 11 behavioral features, fit on the unlabeled training months.

And one more injection level, ``all``: each month gets two campaigns from each of crude, medium,
subtle, llm and takeover. Unlike ``mixed``, nothing in it is built to favor combining signals.

    python -m fakeplays.graph --levels mixed all --seeds 3 --spread-tracks --csv out/graph/x.csv
"""

import argparse
import heapq
import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

from .detector import (BEHAVIOR_FEATURES, SPLIT_AT, _logit, _score, inject_monthly, metrics)

SIM_EDGE = 0.2  # similarity that counts as a neighbor
COHESION = 0.2  # mean pairwise similarity of a track's listeners that makes the track cohesive
MAX_RARE = 100  # cohesion is computed for tracks with at most this many listeners
N_BLOCKS = 15
GRAPH_FEATURES = ["max_sim", "top5_sim", "log_neighbors", "cohesive_share", "rare_cohesion"]
ALL_LEVELS = ("crude", "medium", "subtle", "llm", "takeover")
GRAPH_SCORERS = ["behavioral", "textual", "combined", "graph", "behavioral_graph",
                 "combined_graph", "fraudar", "iforest"]
KEY = ["user_id", "month"]


def _edges(labeled):
    """Plays per (month, account, track), tracks keyed by their artist and title strings."""
    df = labeled[["user_id", "ts", "artist", "track"]]
    month = df["ts"].dt.strftime("%Y-%m")
    track_key = df["artist"].fillna("") + "\x1f" + df["track"].fillna("")
    return df.groupby([month.rename("month"), df["user_id"], track_key.rename("track_key")],
                      sort=False).size().rename("plays").reset_index()


def _month_arrays(e):
    ui, users = pd.factorize(e["user_id"])
    ti, tracks = pd.factorize(e["track_key"])
    listeners = np.bincount(ti, minlength=len(tracks))
    return ui, ti, e["plays"].to_numpy(float), listeners, users


def _similarity(ui, ti, plays, listeners, n_u):
    """Dense account x account IDF-weighted cosine similarity, diagonal zeroed."""
    n_t = len(listeners)
    val = np.log1p(plays) * np.log((n_u + 1) / listeners[ti])
    norm = np.sqrt(np.bincount(ui, val ** 2, minlength=n_u))
    norm[norm == 0] = 1.0
    shared = listeners[ti] >= 2
    A = sparse.csr_matrix((val[shared], (ui[shared], ti[shared])), shape=(n_u, n_t))
    S = (A @ A.T).toarray() / np.outer(norm, norm)
    np.fill_diagonal(S, 0.0)
    return S


def _cohesion(S, ui, ti, listeners, chunk=8000):
    """Mean pairwise similarity of each track's listeners (tracks with 2..MAX_RARE listeners)."""
    coh = np.zeros(len(listeners))
    sel = np.flatnonzero((listeners >= 2) & (listeners <= MAX_RARE))
    pos = np.full(len(listeners), -1)
    pos[sel] = np.arange(len(sel))
    keep = pos[ti] >= 0
    B = sparse.csc_matrix((np.ones(keep.sum()), (ui[keep], pos[ti[keep]])),
                          shape=(S.shape[0], len(sel)))
    for a in range(0, len(sel), chunk):
        Bc = B[:, a:a + chunk]
        pair_sum = np.asarray(Bc.multiply(S @ Bc).sum(axis=0)).ravel()  # sum over ordered pairs
        L = listeners[sel[a:a + chunk]].astype(float)
        coh[sel[a:a + chunk]] = pair_sum / (L * (L - 1))
    return coh


def colisten_features(labeled):
    """Per account-month co-listening features, indexed by (user_id, month)."""
    out = []
    for month, e in _edges(labeled).groupby("month", sort=True):
        ui, ti, plays, listeners, users = _month_arrays(e)
        n_u = len(users)
        S = _similarity(ui, ti, plays, listeners, n_u)
        srt = -np.sort(-S, axis=1)
        coh = _cohesion(S, ui, ti, listeners)
        edge_coh, edge_l = coh[ti], listeners[ti]
        total = np.bincount(ui, plays, minlength=n_u)
        cohesive = (edge_l >= 3) & (edge_coh >= COHESION)
        rare = (edge_l >= 3) & (edge_l <= MAX_RARE)
        rare_plays = np.bincount(ui, plays * rare, minlength=n_u)
        out.append(pd.DataFrame({
            "user_id": users, "month": month,
            "max_sim": srt[:, 0], "top5_sim": srt[:, :5].mean(axis=1),
            "log_neighbors": np.log1p((S >= SIM_EDGE).sum(axis=1)),
            "cohesive_share": np.bincount(ui, plays * cohesive, minlength=n_u) / total,
            "rare_cohesion": np.divide(np.bincount(ui, plays * edge_coh * rare, minlength=n_u),
                                       rare_plays, out=np.zeros(n_u), where=rare_plays > 0),
        }))
    return pd.concat(out, ignore_index=True).set_index(KEY)[GRAPH_FEATURES]


def _peel(ui, ti, w, alive, n_u, n_t):
    """One FRAUDAR greedy peel over the alive edges; returns (account indices, density)."""
    idx = np.flatnonzero(alive)
    nodes_u, nodes_t = ui[idx], ti[idx] + n_u
    deg = np.bincount(nodes_u, w[idx], minlength=n_u + n_t) + \
        np.bincount(nodes_t, w[idx], minlength=n_u + n_t)
    present = np.flatnonzero(deg > 0)
    if len(present) == 0:
        return np.array([], int), 0.0
    # adjacency: node -> positions in idx
    ends = np.r_[nodes_u, nodes_t]
    other = np.r_[nodes_t, nodes_u]
    eid = np.r_[np.arange(len(idx)), np.arange(len(idx))]
    order = np.argsort(ends, kind="stable")
    ends, other, eid = ends[order], other[order], eid[order]
    start = np.searchsorted(ends, np.arange(n_u + n_t + 1))
    wl = w[idx]
    gone_edge = np.zeros(len(idx), bool)
    removed = np.zeros(n_u + n_t, bool)
    f, n_nodes = float(wl.sum()), len(present)
    best, best_step = f / n_nodes, 0
    heap = [(deg[v], v) for v in present]
    heapq.heapify(heap)
    sequence = []
    while heap:
        d, v = heapq.heappop(heap)
        if removed[v] or d != deg[v]:
            continue
        removed[v] = True
        sequence.append(v)
        f -= deg[v]
        n_nodes -= 1
        for k in range(start[v], start[v + 1]):
            j = eid[k]
            if gone_edge[j]:
                continue
            gone_edge[j] = True
            u = other[k]
            deg[u] -= wl[j]
            if not removed[u]:
                heapq.heappush(heap, (deg[u], u))
        if n_nodes > 0 and f / n_nodes > best:
            best, best_step = f / n_nodes, len(sequence)
    block = np.array(sequence[best_step:], int)
    return block[block < n_u], best


def fraudar_scores(labeled, months=None, n_blocks=N_BLOCKS):
    """FRAUDAR block density per account-month (0 outside every block), indexed by (user_id, month)."""
    out = []
    for month, e in _edges(labeled).groupby("month", sort=True):
        if months is not None and month not in set(months):
            continue
        ui, ti, _, listeners, users = _month_arrays(e)
        n_u, n_t = len(users), len(listeners)
        w = 1.0 / np.log(listeners[ti] + 5.0)
        alive = np.ones(len(ui), bool)
        score = np.zeros(n_u)
        for _ in range(n_blocks):
            block, density = _peel(ui, ti, w, alive, n_u, n_t)
            if len(block) == 0 or density <= 0:
                break
            score[block] = np.where(score[block] == 0, density, score[block])
            alive &= ~np.isin(ui, block)
        out.append(pd.DataFrame({"user_id": users, "month": month, "fraudar": score}))
    return pd.concat(out, ignore_index=True).set_index(KEY)["fraudar"]


def inject_monthly_all(real, seed=0, per_level=2, **kwargs):
    """``per_level`` campaigns from each level in ``ALL_LEVELS``, in every month of ``real``."""
    base = real.assign(is_injected=False, campaign_id=None, campaign_track=False, level=None)
    fakes = []
    for i, level in enumerate(ALL_LEVELS):
        part = inject_monthly(real, level, n_campaigns=per_level, seed=seed * 100 + i * 10, **kwargs)
        fakes.append(part[part["is_injected"]])
    out = pd.concat([base] + fakes, ignore_index=True)
    return out.sort_values(["ts", "user_id"], kind="stable").reset_index(drop=True)


def disjoint_tracks(labeled, seed=0):
    """The graph-aware adversary: no two accounts of a campaign share a campaign track.

    Each campaign's tracks are dealt out among its accounts (account ``j`` of ``n`` gets every
    ``n``-th track), and each campaign play is moved to a random track of its own account's share.
    Plays per account, timing and titles' style are unchanged; only who-plays-what changes. Needs
    ``spread_tracks``: with 8 tracks per campaign there is nothing to deal out.
    """
    rng = np.random.default_rng(seed)
    out = labeled.copy()
    cols = ["artist_id", "artist", "track_id", "track"]
    camp = out.index[out["campaign_track"].to_numpy(bool)]
    for _, rows in out.loc[camp].groupby("campaign_id", sort=False):
        catalog = rows[cols].drop_duplicates().to_numpy()
        accounts = rows["user_id"].unique()
        if len(catalog) < len(accounts):
            continue
        for j, (_, own) in enumerate(rows.groupby("user_id", sort=False)):
            share = catalog[j::len(accounts)]
            pick = share[rng.integers(0, len(share), len(own))]
            out.loc[own.index, cols] = pick
    return out


def inject_level(real, level, seed=0, disjoint=False, **kwargs):
    if level == "all":
        labeled = inject_monthly_all(real, seed=seed, **kwargs)
    else:
        labeled = inject_monthly(real, level, seed=seed, **kwargs)
    return disjoint_tracks(labeled, seed) if disjoint else labeled


def score_graph(labeled, seed=0, split_at=SPLIT_AT, n_blocks=N_BLOCKS):
    """D2's test account-months with the graph scorers and the two baselines added."""
    test, ex = _score(labeled, seed, split_at, extra=True)
    train, folds = ex["train"], ex["folds"]
    G = colisten_features(labeled)
    train, test = train.join(G, on=KEY), test.join(G, on=KEY)
    y = train["label"].to_numpy()
    hgb = HistGradientBoostingClassifier(class_weight="balanced", random_state=seed)
    g_oof = cross_val_predict(hgb, train[GRAPH_FEATURES], y, cv=folds, method="predict_proba")[:, 1]
    test["p_graph"] = hgb.fit(train[GRAPH_FEATURES], y).predict_proba(test[GRAPH_FEATURES])[:, 1]

    def stack(fit_cols, test_cols):
        lr = LogisticRegression(class_weight="balanced")
        lr.fit(np.column_stack([_logit(np.asarray(c)) for c in fit_cols]), y)
        return lr.predict_proba(np.column_stack([_logit(np.asarray(c)) for c in test_cols]))[:, 1]

    test["p_behavioral_graph"] = stack([train["oof_behavioral"], g_oof],
                                       [test["p_behavioral"], test["p_graph"]])
    test["p_combined_graph"] = stack([train["oof_behavioral"], train["oof_textual"], g_oof],
                                     [test["p_behavioral"], test["p_textual"], test["p_graph"]])
    F = fraudar_scores(labeled, months=test["month"].unique(), n_blocks=n_blocks)
    test["p_fraudar"] = F.reindex(pd.MultiIndex.from_frame(test[KEY])).fillna(0.0).to_numpy()
    iso = IsolationForest(n_estimators=300, random_state=seed).fit(train[BEHAVIOR_FEATURES])
    test["p_iforest"] = -iso.score_samples(test[BEHAVIOR_FEATURES])
    return test


def table(test):
    return pd.DataFrame([{"scorer": name, "test_accounts": len(test),
                          "test_bots": int(test["label"].sum()),
                          **metrics(test["label"], test["p_" + name], test["fake_streams"])}
                         for name in GRAPH_SCORERS])


REVIEW_BUDGETS = (5, 10, 20, 40)
REVIEW_SCORES = ["combined", "combined_graph", "graph"]


def review_rows(test, budgets=REVIEW_BUDGETS):
    """D3's top-k reviewer queue, ordered by each score in ``REVIEW_SCORES`` (one month, one budget)."""
    from .review import _top, simulate
    rows = []
    for name in REVIEW_SCORES:
        def policy(frame, budget, col="p_" + name):
            return _top(frame[col], budget), frame.index[:0]
        for b in budgets:
            r = simulate(test, policy, b)
            rows.append({"queue_by": name, "budget": b, "recall": r["recall"],
                         "stream_recall": r["stream_recall"], "false_actions": r["false_actions"]})
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--real", default="out/real.parquet")
    p.add_argument("--levels", nargs="+", default=["mixed", "all"])
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--split-at", default=SPLIT_AT)
    p.add_argument("--spread-tracks", action="store_true")
    p.add_argument("--disjoint-tracks", action="store_true",
                   help="graph-aware adversary: campaign accounts share no campaign track (needs --spread-tracks)")
    p.add_argument("--pairs", nargs="*", help="train months (YYYY-MM) read from --parts instead of --real; "
                   "campaigns sized as in fakeplays.pairs")
    p.add_argument("--parts", default="data/quarters")
    p.add_argument("--csv")
    args = p.parse_args(argv)
    pd.set_option("display.width", 200)
    from .pairs import campaign_streams, load_pair, next_month
    slices = ([(m, load_pair, f"{next_month(m)}-01") for m in args.pairs] if args.pairs
              else [(None, None, args.split_at)])
    tables, reviews = [], []
    for month, loader, split_at in slices:
        real = loader(args.parts, month) if loader else pd.read_parquet(args.real)
        size = {"streams_per_campaign": campaign_streams(real)} if loader else {}
        for level in args.levels:
            for seed in range(args.seed_start, args.seed_start + args.seeds):
                t0 = time.time()
                labeled = inject_level(real, level, seed=seed, spread_tracks=args.spread_tracks,
                                       disjoint=args.disjoint_tracks, **size)
                test = score_graph(labeled, seed, split_at)
                tag = dict(level=level, seed=seed, spread_tracks=args.spread_tracks,
                           disjoint_tracks=args.disjoint_tracks, train_month=month or "2008-09")
                t = table(test).assign(**tag)
                tables.append(t)
                reviews.append(review_rows(test).assign(**tag))
                _report(t, test, level, seed, args, time.time() - t0, month)
                if args.csv:
                    pd.concat(tables).to_csv(args.csv, index=False)
                    pd.concat(reviews).to_csv(args.csv.replace(".csv", "_review.csv"), index=False)
    cols = ["average_precision", "roc_auc", "recall_at_1pct_fpr", "dollar_recall_at_1pct_fpr"]
    print("\n== mean over seeds" + (" and pairs" if args.pairs else ""))
    print(pd.concat(tables).groupby(["level", "scorer"], sort=False)[cols].mean().round(3).to_string())
    print("\n== review queue: recall by budget (mean)")
    print(pd.concat(reviews).groupby(["level", "queue_by", "budget"], sort=False)["recall"].mean()
          .unstack().round(3).to_string())


def _report(t, test, level, seed, args, secs, month):
    print(f"\n== {month or '2008-09'} {level}, seed {seed}, spread_tracks={args.spread_tracks}, "
          f"disjoint={args.disjoint_tracks}: {len(test)} test ({int(test['label'].sum())} bots), "
          f"{secs:.0f}s", flush=True)
    print(t[["scorer", "average_precision", "roc_auc", "recall_at_1pct_fpr",
             "dollar_recall_at_1pct_fpr"]].round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
