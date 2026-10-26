"""Pro-rata royalty dilution in dollars.

Under pro-rata payout a fixed pool ``P`` is split by each artist's share of all streams. The
pool is funded by subscribers, so fake streams do not grow it: they only move money. A campaign
whose own tracks get ``f`` plays, in a month of ``S`` legitimate plays plus ``c`` cover plays,
takes ``P * f / (S + c + f)`` away from legitimate artists. With no cover plays this is the
``P * f / (S + f)`` estimator in the evaluation plan (§3.3).

The figures illustrate the mechanism on synthetic injections; they are not an estimate of any
platform's real loss.
"""

import pandas as pd

# Illustrative per-stream rate used to size the pool from the real slice. Public estimates for
# Spotify sit around $0.003-0.005; the dilution figures scale linearly with this choice.
RATE_PER_STREAM = 0.004


def dilution(pool, legit_streams, fake_streams, cover_streams=0):
    """Dollars moved from legitimate artists to the fraudulent artist."""
    if min(pool, legit_streams, fake_streams, cover_streams) < 0:
        raise ValueError("pool and stream counts must be non-negative")
    total = legit_streams + cover_streams + fake_streams
    if total == 0:
        raise ValueError("no streams: the pool cannot be split")
    return pool * fake_streams / total


def payouts(events, pool):
    """Each artist's pro-rata share of ``pool``, by ``artist_id`` (falling back to name)."""
    key = events["artist_id"].fillna("name:" + events["artist"])
    return pool * key.value_counts(normalize=True)


def dilution_report(labeled, rate=RATE_PER_STREAM):
    """One row per campaign: its plays, the dollars it diverted, and the same check computed
    directly from the pro-rata payouts.

    ``labeled`` is the output of ``inject``. Each campaign is scored on its own (real plays plus
    that campaign only), which is the marginal harm a detector averts by catching it.
    """
    real = labeled[~labeled["is_injected"]]
    pool = rate * len(real)
    rows = []
    for cid, camp in labeled[labeled["is_injected"]].groupby("campaign_id"):
        fake = int(camp["campaign_track"].sum())
        cover = len(camp) - fake
        dollars = dilution(pool, len(real), fake, cover)
        shares = payouts(pd.concat([real, camp]), pool)
        direct = float(shares.get(f"fake_artist_{cid}", 0.0))
        rows.append({"campaign_id": cid, "level": camp["level"].iat[0], "bots": camp["user_id"].nunique(),
                     "fake_streams": fake, "cover_streams": cover, "pool_usd": pool,
                     "dilution_usd": dollars, "check_usd": direct})
    return pd.DataFrame(rows)
