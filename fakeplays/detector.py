"""D2: multimodal fraud detector — behavioral, textual and combined scores per account-month.

The detection unit is an account-month (``user_id`` x calendar month). Its label is whether the
account is a bot (any injected play); ``fake_streams`` counts its campaign-track plays, which is
what the dollars follow under pro-rata payout.

**Split.** Random splits leak the future, so the split is chronological: train on the months
before ``split_at`` (default 2008-10-01, i.e. September 2008) and test on the months from it on
(October). Users are also kept disjoint: a seeded shuffle puts half of the test-period users in
the test set, and no account-month of those users is used for training. Everyone else's earlier
months are training data.

**Campaigns per month.** D1's ``crude`` and ``medium`` campaigns all start in the first half of
the slice, so injecting once into Sep-Oct leaves October with no crude or medium bots, and a
single ``subtle`` injection reuses the same campaigns (and titles) in both months, which lets a
title model memorize them. ``inject_monthly`` therefore injects each month on its own with its
own seed: the test month holds new campaigns with titles never seen in training, as a platform
would face. For the ``llm`` level, each month draws from its own half of the LLM title pool.

**Scorers.**

- behavioral: timing and play-count features per account-month (``behavior_features``) ->
  HistGradientBoosting with balanced class weights.
- textual: a title-level classifier on track titles and artist names (char_wb 2-4 TF-IDF plus a
  few stylometric features -> logistic regression), aggregated to the account. A fine-tuned
  DistilBERT is out of scope here: ``transformers`` is not installed.
- combined: a logistic-regression stacker on the two scores, fit on out-of-fold training scores.

Ids are never features: bot and fake-catalog ids carry their label in their prefix, and real
rows often miss MusicBrainz ids while injected rows never do. Tracks are keyed by their artist
and title strings instead.
"""

import argparse
import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from .inject import REPLAY_FRACTION, SHARE_QUANTILE, inject

SPLIT_AT = "2008-10-01"
SESSION_GAP = 30 * 60  # seconds; a longer pause starts a new session
LOW_COUNT = 5  # a track with fewer plays than this in the month counts as obscure
MIN_ARTIST_PLAYS = 5  # textual score: only artists an account played this often can flag it
MAX_NEGATIVE_TITLES = 40_000  # cap on real strings in the title model, for speed
FPR = 0.01

BEHAVIOR_FEATURES = ["log_plays", "active_days", "log_plays_per_day", "log_gap_median",
                     "log_gap_iqr", "hour_entropy", "top_artist_share", "low_count_share",
                     "log_track_listeners", "distinct_track_ratio", "log_max_hour_plays"]
STYLE_FEATURES = ["log_length", "words", "digit_share", "title_case_share", "punct_share",
                  "non_ascii_share"]
SCORERS = ["behavioral", "textual", "combined"]
# Textual scorer variants: name -> (title model, name of its stacked combination). The first is
# the main textual scorer; the others are ablations.
TEXT_VARIANTS = {"textual": ("ngram", "combined"),
                 "textual_char_only": ("char", "combined_no_stylometric"),
                 "textual_bert": ("bert", "combined_bert")}


def inject_monthly(real, level, n_campaigns=10, streams_per_campaign=2500, seed=0, **kwargs):
    """``inject`` run separately on each calendar month, so every month has its own campaigns.

    The default 2,500 campaign plays per campaign per month keeps a two-month slice at D1's
    total of 10 x 5,000. Bot, campaign and fake-catalog ids get the month in them, since the
    injector would otherwise reuse the same ids in every month. ``kwargs`` go to ``inject``
    (``share_quantile``, ``replay_fraction``, ``spread_tracks``). Hijacked real accounts (``takeover``) keep their ids.
    """
    month = real["ts"].dt.strftime("%Y-%m")
    parts = []
    for k, m in enumerate(sorted(month.unique())):
        part = inject(real[month == m], level, n_campaigns, streams_per_campaign, seed=seed + k,
                      title_part=k, **kwargs)
        fake, camp = part["is_injected"].to_numpy(bool), part["campaign_track"].to_numpy(bool)
        part.loc[fake, "user_id"] = part.loc[fake, "user_id"].str.replace("bot_", f"bot_{m}_", n=1)
        part.loc[fake, "campaign_id"] = f"{m}_" + part.loc[fake, "campaign_id"]
        for col in ["artist_id", "track_id"]:  # cover plays keep their real ids
            part.loc[camp, col] = part.loc[camp, col] + f"_{m}"
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def _accounts(labeled):
    """One row per account-month with its label, fake streams and campaign."""
    df = labeled.assign(month=labeled["ts"].dt.strftime("%Y-%m"))
    acc = df.groupby(["user_id", "month"], sort=True).agg(
        label=("is_injected", "any"), fake_streams=("campaign_track", "sum"),
        campaign_id=("campaign_id", "first"))
    acc["fake_streams"] = acc["fake_streams"].astype(int)
    return acc.reset_index()


def behavior_features(labeled):
    """Per account-month features from timing and play counts only, indexed by (user_id, month).

    Obscurity and listener counts are computed over everyone's plays in the same month, which a
    platform sees without any labels.
    """
    df = labeled[["user_id", "ts", "artist", "track"]].copy()
    df["month"] = df["ts"].dt.strftime("%Y-%m")
    df = df.sort_values(["user_id", "ts"], kind="stable")
    df["track_key"] = df["artist"].fillna("") + "\x1f" + df["track"].fillna("")
    key = ["user_id", "month"]
    g = df.groupby(key, sort=True)

    plays = g.size()
    days = g["ts"].apply(lambda t: t.dt.floor("D").nunique())
    gap = df.groupby(key)["ts"].diff().dt.total_seconds()
    in_session = df.loc[gap.notna() & (gap <= SESSION_GAP), key].assign(gap=gap)
    gq = in_session.groupby(key)["gap"].quantile([0.25, 0.5, 0.75]).unstack()
    hours = df.groupby(key + [df["ts"].dt.hour]).size()
    p = hours / hours.groupby(level=[0, 1]).transform("sum")
    entropy = (-(p * np.log2(p))).groupby(level=[0, 1]).sum()
    top_artist = df.groupby(key + ["artist"]).size().groupby(level=[0, 1]).max()
    tm = df.groupby(["month", "track_key"])
    df["track_plays"] = tm["ts"].transform("size")
    df["track_listeners"] = tm["user_id"].transform("nunique")
    hour_plays = df.groupby(key + [df["ts"].dt.floor("h")]).size().groupby(level=[0, 1]).max()

    out = pd.DataFrame({
        "log_plays": np.log1p(plays),
        "active_days": days,
        "log_plays_per_day": np.log1p(plays / days),
        "log_gap_median": np.log1p(gq.get(0.5)),
        "log_gap_iqr": np.log1p(gq.get(0.75) - gq.get(0.25)),
        "hour_entropy": entropy,
        "top_artist_share": top_artist / plays,
        "low_count_share": (df["track_plays"] < LOW_COUNT).groupby([df[k] for k in key]).mean(),
        "log_track_listeners": np.log1p(df["track_listeners"]).groupby([df[k] for k in key]).mean(),
        "distinct_track_ratio": g["track_key"].nunique() / plays,
        "log_max_hour_plays": np.log1p(hour_plays),
    })
    # An account-month without two plays within a session has no gaps: mark it, don't drop it.
    return out[BEHAVIOR_FEATURES].fillna(-1.0)


def style_features(strings):
    """Stylometric features of title strings: shape, not content.

    Deliberately left out: the share of words found in the real-title vocabulary. All three
    title generators draw their words from real titles or common English, so it carries no
    signal by construction, and a vocabulary built from the same month would include the fake
    titles' own words.
    """
    s = pd.Series(list(strings), dtype=object).fillna("").astype(str)
    n = s.str.len().clip(lower=1)
    words = s.str.split()
    n_words = words.str.len().clip(lower=1)
    return pd.DataFrame({
        "log_length": np.log1p(s.str.len()),
        "words": words.str.len(),
        "digit_share": s.str.count(r"\d") / n,
        "title_case_share": words.apply(lambda w: sum(x[:1].isupper() for x in w)) / n_words,
        "punct_share": s.str.count(r"[^\w\s]") / n,
        "non_ascii_share": s.str.count(r"[^\x00-\x7f]") / n,
    })[STYLE_FEATURES].to_numpy(dtype=float)


def _title_model(pos, neg, stylometric, seed):
    """Fit the title classifier; return a function scoring an array of strings."""
    pos = sorted(set(pos))
    neg = sorted(set(neg) - set(pos))
    if not pos or not neg:
        raise ValueError("title model needs both generated and real titles")
    if len(neg) > MAX_NEGATIVE_TITLES:
        neg = list(np.random.default_rng(seed).choice(neg, MAX_NEGATIVE_TITLES, replace=False))
    text = pos + neg
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True)
    parts = [vec.fit_transform(text)]
    scaler = None
    if stylometric:
        scaler = StandardScaler().fit(style_features(text))
        parts.append(sparse.csr_matrix(scaler.transform(style_features(text))))
    model = LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0)
    model.fit(sparse.hstack(parts).tocsr(), y)

    def score(strings):
        strings = list(strings)
        parts = [vec.transform(strings)]
        if scaler is not None:
            parts.append(sparse.csr_matrix(scaler.transform(style_features(strings))))
        return model.predict_proba(sparse.hstack(parts).tocsr())[:, 1]
    return score


def _textual(train_plays, score_plays, model, seed, return_model=False):
    """Account-month textual scores for ``score_plays``, from a title model fit on ``train_plays``.

    A play scores the mean of its track title's and artist name's scores. The account score is
    the max over artists it played at least ``MIN_ARTIST_PLAYS`` times of that artist's mean play
    score (or the mean over all its plays if no artist qualifies). The max rather than a
    play-weighted mean, because a subtle bot's campaign plays are a minority of its listening and
    a mean would dilute them away; the play floor keeps one odd-looking song from flagging a
    real listener.
    """
    camp = train_plays["campaign_track"].astype(bool)
    pos = pd.concat([train_plays.loc[camp, "track"], train_plays.loc[camp, "artist"]])
    neg = pd.concat([train_plays.loc[~camp, "track"], train_plays.loc[~camp, "artist"]])
    if model == "bert":
        from .bert import fit_title_model  # torch is only needed for this variant
        score = fit_title_model(pos.dropna(), neg.dropna(), seed)
    else:
        score = _title_model(pos.dropna(), neg.dropna(), model == "ngram", seed)
    scores = account_text_scores(score, score_plays)
    if model == "bert" and not return_model:
        from .bert import release
        release(score)  # an out-of-fold model is not needed again; free its GPU memory now
    return (scores, score) if return_model else scores


def account_text_scores(score, score_plays):
    """Account-month textual scores of ``score_plays`` under a fitted title model (see ``_textual``)."""
    strings = pd.unique(pd.concat([score_plays["track"], score_plays["artist"]]).fillna(""))
    lookup = pd.Series(score(strings), index=strings)
    p = (lookup.reindex(score_plays["track"].fillna("")).to_numpy()
         + lookup.reindex(score_plays["artist"].fillna("")).to_numpy()) / 2
    df = pd.DataFrame({"user_id": score_plays["user_id"].to_numpy(), "p": p,
                       "month": score_plays["ts"].dt.strftime("%Y-%m").to_numpy(),
                       "artist": score_plays["artist"].fillna("").to_numpy()})
    by_artist = df.groupby(["user_id", "month", "artist"])["p"].agg(["mean", "size"])
    qualified = by_artist[by_artist["size"] >= MIN_ARTIST_PLAYS]["mean"].groupby(level=[0, 1]).max()
    fallback = df.groupby(["user_id", "month"])["p"].mean()
    return qualified.reindex(fallback.index).fillna(fallback)


def split(labeled, seed=0, split_at=SPLIT_AT):
    """Account-month table with a ``part`` column: "train", "test" or None (unused).

    Test = a seeded half of the users active from ``split_at`` on, in those months. Train = every
    account-month before ``split_at`` whose user is not a test user.
    """
    acc = _accounts(labeled)
    late = pd.to_datetime(acc["month"] + "-01", utc=True) >= pd.Timestamp(split_at, tz="UTC")
    users = np.sort(acc.loc[late, "user_id"].unique())
    rng = np.random.default_rng(seed)
    test_users = set(rng.choice(users, len(users) // 2, replace=False))
    in_test = acc["user_id"].isin(test_users)
    acc["part"] = np.where(late & in_test, "test", np.where(~late & ~in_test, "train", None))
    for part in ["train", "test"]:
        y = acc.loc[acc["part"] == part, "label"]
        if y.all() or not y.any():
            raise ValueError(f"{part} accounts hold only one class; each period needs its own "
                             "campaigns (see inject_monthly)")
    return acc


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _score(labeled, seed=0, split_at=SPLIT_AT, keep_models=False, bert=False, extra=False):
    """Test account-months with all scores, including the ablations and the campaign id.

    With ``keep_models``, also return the fitted behavioral model, title model and stacker of
    the full detector, for serving them (D4); with ``bert`` too, also the DistilBERT title model
    and its stacker (``title_bert``, ``stack_bert``). ``bert`` adds the DistilBERT textual variant.
    With ``extra``, also return the training account-months with their out-of-fold behavioral and
    textual scores (``oof_behavioral``, ``oof_textual``) and the campaign-grouped folds, so another
    signal can be stacked on the same folds (``fakeplays.graph``).
    """
    acc = split(labeled, seed, split_at)
    X = behavior_features(labeled)
    key = ["user_id", "month"]
    acc = acc.join(X, on=key)
    train = acc[acc["part"] == "train"].reset_index(drop=True)
    test = acc[acc["part"] == "test"].reset_index(drop=True)
    y = train["label"].to_numpy()
    # Bots of one campaign are near-clones and share titles: keep a campaign inside one fold.
    groups = train["campaign_id"].fillna(train["user_id"]).to_numpy()
    folds = list(GroupKFold(n_splits=min(5, len(set(groups[y])))).split(train, y, groups))

    plays = labeled.assign(month=labeled["ts"].dt.strftime("%Y-%m"))
    play_key = plays["user_id"] + "|" + plays["month"]

    def plays_of(accounts):
        return plays[play_key.isin(accounts["user_id"] + "|" + accounts["month"])]
    train_plays, test_plays = plays_of(train), plays_of(test)

    hgb = HistGradientBoostingClassifier(class_weight="balanced", random_state=seed)
    beh_oof = cross_val_predict(hgb, train[BEHAVIOR_FEATURES], y, cv=folds,
                                method="predict_proba")[:, 1]
    test["p_behavioral"] = hgb.fit(train[BEHAVIOR_FEATURES], y).predict_proba(
        test[BEHAVIOR_FEATURES])[:, 1]

    def text_scores(model):
        oof = np.zeros(len(train))
        for fit_idx, held in folds:
            held_acc = train.loc[held, key]
            s = _textual(plays_of(train.loc[fit_idx]), plays_of(held_acc), model, seed)
            oof[held] = s.reindex(pd.MultiIndex.from_frame(held_acc)).to_numpy()
        full, title = _textual(train_plays, test_plays, model, seed, return_model=True)
        return oof, full.reindex(pd.MultiIndex.from_frame(test[key])).to_numpy(), title

    models = {"behavioral": hgb}

    for name, (model, combined) in TEXT_VARIANTS.items():
        if model == "bert" and not bert:
            continue
        oof, p_test, title = text_scores(model)
        test["p_" + name] = p_test
        stack = LogisticRegression(class_weight="balanced")
        stack.fit(np.c_[_logit(beh_oof), _logit(oof)], y)
        test["p_" + combined] = stack.predict_proba(
            np.c_[_logit(test["p_behavioral"]), _logit(p_test)])[:, 1]
        if name == "textual":
            models.update(title=title, stack=stack)
            text_oof = oof
        elif name == "textual_bert":
            models.update(title_bert=title, stack_bert=stack)
    test.attrs["train_accounts"], test.attrs["train_bots"] = len(train), int(y.sum())
    if extra:
        return test, {"train": train.assign(oof_behavioral=beh_oof, oof_textual=text_oof),
                      "folds": folds}
    return (test, models) if keep_models else test


def score_accounts(labeled, seed=0, split_at=SPLIT_AT):
    """Test account-months scored by each detector: the interface the D3 review queue reads."""
    test = _score(labeled, seed, split_at)
    return test[["user_id", "month", "label", "fake_streams", "p_behavioral", "p_textual",
                 "p_combined"]]


def flagged_at_fpr(label, score, fpr_target=FPR):
    """Accounts flagged at the loosest threshold whose false-positive rate stays within target."""
    fpr, _, thr = roc_curve(label, score)
    return score >= thr[fpr <= fpr_target].min()


def metrics(label, score, fake_streams):
    label, score = np.asarray(label, bool), np.asarray(score, float)
    flag = flagged_at_fpr(label, score)
    fake_streams = np.asarray(fake_streams, float)
    return {"average_precision": average_precision_score(label, score),
            "roc_auc": roc_auc_score(label, score),
            "recall_at_1pct_fpr": float(flag[label].mean()),
            "dollar_recall_at_1pct_fpr": float(fake_streams[flag].sum() / fake_streams.sum())}


def _table(test):
    rows = [{"scorer": name, "ablation": name not in SCORERS, "test_accounts": len(test),
             "test_bots": int(test["label"].sum()),
             **metrics(test["label"], test["p_" + name], test["fake_streams"])}
            for name in SCORERS + [n for pair in list(TEXT_VARIANTS.items())[1:] for n in (pair[0], pair[1][1])]
            if "p_" + name in test]
    return pd.DataFrame(rows)


def evaluate(labeled, seed=0, split_at=SPLIT_AT, bert=False):
    """One row per scorer (ablations flagged): AP, ROC-AUC, recall and dollar recall at 1% FPR."""
    return _table(_score(labeled, seed, split_at, bert=bert))


def overlap(test):
    """Per test campaign: bots, and how many each of behavioral / textual catch at 1% FPR."""
    flags = {name: flagged_at_fpr(test["label"], test["p_" + name])
             for name in ["behavioral", "textual"]}
    bots = test.assign(beh=flags["behavioral"], text=flags["textual"])[test["label"]]
    return bots.groupby("campaign_id").agg(
        bots=("user_id", "size"), fake_streams=("fake_streams", "sum"),
        behavioral=("beh", "sum"), textual=("text", "sum"),
        both=("beh", lambda s: int((s & bots.loc[s.index, "text"]).sum())),
        neither=("beh", lambda s: int((~s & ~bots.loc[s.index, "text"]).sum())))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--real", default="out/real.parquet")
    p.add_argument("--levels", nargs="+", default=["crude", "medium", "subtle"])
    p.add_argument("--seeds", type=int, default=1, help="injection + user-split seeds to run")
    p.add_argument("--seed-start", type=int, default=0, help="first seed (to split seeds across processes)")
    p.add_argument("--split-at", default=SPLIT_AT)
    p.add_argument("--bert", action="store_true", help="add the DistilBERT textual variant")
    p.add_argument("--share-quantile", type=float, default=SHARE_QUANTILE,
                   help="mimic bots' campaign share quantile (0 with --replay-fraction 1: pre-2026-10-27)")
    p.add_argument("--replay-fraction", type=float, default=REPLAY_FRACTION)
    p.add_argument("--spread-tracks", action="store_true",
                   help="spread each campaign over tracks with real per-track play counts (inject.spread_tracks)")
    p.add_argument("--csv", help="also write the per-seed table here")
    args = p.parse_args(argv)
    real = pd.read_parquet(args.real)
    pd.set_option("display.width", 200)
    tables = []
    for level in args.levels:
        for seed in range(args.seed_start, args.seed_start + args.seeds):
            t0 = time.time()
            labeled = inject_monthly(real, level, seed=seed, share_quantile=args.share_quantile,
                                     replay_fraction=args.replay_fraction,
                                     spread_tracks=args.spread_tracks)
            test = _score(labeled, seed, args.split_at, bert=args.bert)
            table = _table(test).assign(level=level, seed=seed)
            tables.append(table)
            print(f"\n== {level}, seed {seed}: {test.attrs['train_accounts']} train account-months "
                  f"({test.attrs['train_bots']} bots), {len(test)} test ({int(test['label'].sum())}"
                  f" bots), {time.time() - t0:.0f}s")
            print(table.drop(columns=["level", "seed"]).round(3).to_string(index=False))
            print(overlap(test).to_string())
    if args.csv:
        pd.concat(tables).to_csv(args.csv, index=False)
    if args.seeds > 1:
        cols = ["average_precision", "roc_auc", "recall_at_1pct_fpr", "dollar_recall_at_1pct_fpr"]
        print("\n== mean over seeds")
        print(pd.concat(tables).groupby(["level", "scorer"], sort=False)[cols].mean().round(3)
              .to_string())


if __name__ == "__main__":
    main()
