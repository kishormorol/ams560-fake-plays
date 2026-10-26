"""D3: which accounts a human reviewer looks at when only ``budget`` fit in a period.

A detector score is not a decision. Platforms act through a review queue of fixed size, so the
evaluation plan scores policies by recall at a fixed reviewer budget; a threshold with no
capacity limit is not a baseline, because it can buy recall with unlimited reviewer time. The
setting is workload-constrained deferral (Alves et al., TMLR 2024).

The baseline reviews the top ``budget`` accounts by ``p_combined``. The proposal's policy,
``joint_uncertainty``, reads the behavioral and textual scores separately: a combined score
averages away a case where one modality is sure and the other sees nothing, which is exactly a
bot that fooled one detector, and a reviewer is what resolves it. Optionally, accounts where
both signals are confident are actioned without review, and those false positives are counted.

Policies see only observable columns. ``label`` and ``fake_streams`` are outcomes: they are
read by ``simulate`` to score a selection, never by a policy to make one.
"""

import numpy as np
import pandas as pd

from fakeplays.dilution import dilution

SIGNALS = ["p_behavioral", "p_textual", "p_combined"]

# Fixed constants, not tuned on any test labels. 0.9/0.1 mark "both modalities confident": an
# account only skips review when two independent views agree strongly. The disagreement weight
# 1/2 makes the review score equal max(p_b, p_t) when p_combined is their mean, i.e. the queue
# trusts whichever modality is more alarmed. ``tune_weight`` can replace it from a separate,
# labeled calibration frame.
AUTO_FLAG = 0.9
AUTO_CLEAR = 0.1
DISAGREE_WEIGHT = 0.5


def _top(score, budget):
    """Index of the ``budget`` highest scores; ties keep frame order so results are repeatable."""
    if budget < 0:
        raise ValueError("budget must be non-negative")
    order = np.argsort(-np.asarray(score, dtype=float), kind="stable")
    return score.index[order[:budget]]


def top_combined(scored, budget):
    """Baseline: review the top ``budget`` by ``p_combined``. Returns (reviewed, auto_flagged)."""
    return _top(scored["p_combined"], budget), scored.index[:0]


def top_expected_value(scored, budget):
    """Review by ``p_combined`` × the account's total plays, a decision-time proxy for the
    streams at stake. Needs a ``plays`` column; ``fake_streams`` is a label and is not used."""
    if "plays" not in scored:
        raise KeyError("top_expected_value needs an observable 'plays' column")
    return _top(scored["p_combined"] * scored["plays"], budget), scored.index[:0]


def joint_score(scored, weight=DISAGREE_WEIGHT):
    """Review priority: combined score plus a bonus for the two modalities disagreeing."""
    return scored["p_combined"] + weight * (scored["p_behavioral"] - scored["p_textual"]).abs()


def joint_uncertainty(scored, budget, auto_flag=False, hi=AUTO_FLAG, lo=AUTO_CLEAR,
                      weight=DISAGREE_WEIGHT):
    """The proposal's policy. Returns (reviewed, auto_flagged).

    With ``auto_flag``, accounts where both signals are >= ``hi`` are actioned without review.
    Accounts where both are <= ``lo`` go to the back of the queue (cleared unless budget is left
    over). The rest are reviewed in order of ``joint_score``.
    """
    pb, pt = scored["p_behavioral"], scored["p_textual"]
    auto = scored.index[(pb >= hi) & (pt >= hi)] if auto_flag else scored.index[:0]
    rest = scored.drop(index=auto)
    cleared = (rest["p_behavioral"] <= lo) & (rest["p_textual"] <= lo)
    score = joint_score(rest, weight) - 10.0 * cleared  # scores live in [0, 1.5]: cleared go last
    return _top(score, budget), auto


def joint_uncertainty_auto(scored, budget):
    """``joint_uncertainty`` with the auto-flag region on."""
    return joint_uncertainty(scored, budget, auto_flag=True)


def simulate(scored, policy, budget, reviewer_accuracy=1.0, seed=0):
    """Run one policy at one budget and score its actions against the labels.

    ``budget`` is per period: if ``scored`` has a ``period`` column the policy runs once per
    period, otherwise the whole frame is one period. A reviewed bot is caught with probability
    ``reviewer_accuracy``; a reviewed real account is wrongly actioned with probability
    ``1 - reviewer_accuracy``. Each account's reviewer draw depends only on ``seed`` and its row,
    so policies are compared on the same reviewer luck. Auto-flagged accounts are always actioned.
    """
    if not 0 <= reviewer_accuracy <= 1:
        raise ValueError("reviewer_accuracy must be in [0, 1]")
    groups = scored.groupby("period", sort=False) if "period" in scored else [(None, scored)]
    reviewed, auto = [], []
    for _, frame in groups:
        r, a = policy(frame, budget)
        if len(r) > budget:
            raise RuntimeError(f"policy reviewed {len(r)} accounts on a budget of {budget}")
        reviewed.extend(r)
        auto.extend(a)
    draw = pd.Series(np.random.default_rng(seed).random(len(scored)), index=scored.index)
    is_rev = scored.index.isin(reviewed)
    is_auto = scored.index.isin(auto)
    bot = scored["label"].astype(bool).to_numpy()
    correct = (draw < reviewer_accuracy).to_numpy()
    caught = bot & ((is_rev & correct) | is_auto)
    review_fp = ~bot & is_rev & ~correct
    auto_fp = ~bot & is_auto
    fake = scored["fake_streams"].to_numpy()
    return {"reviewed": int(is_rev.sum()), "auto_flagged": int(is_auto.sum()),
            "bots": int(bot.sum()), "bots_caught": int(caught.sum()),
            "false_actions": int((review_fp | auto_fp).sum()),
            "review_false_actions": int(review_fp.sum()), "auto_false_actions": int(auto_fp.sum()),
            "recall": caught.sum() / bot.sum() if bot.any() else np.nan,
            "fake_streams_caught": int(fake[caught].sum()),
            "stream_recall": fake[caught].sum() / fake.sum() if fake.sum() else np.nan}


def default_policies(scored):
    """Baseline, joint policy without and with auto-flag, and the EV policy when ``plays`` exists."""
    pols = {"top_combined": top_combined, "joint_uncertainty": joint_uncertainty,
            "joint_uncertainty_auto": joint_uncertainty_auto}
    if "plays" in scored:
        pols["top_expected_value"] = top_expected_value
    return pols


def compare(scored, budgets, policies=None, reviewer_accuracy=1.0, seed=0):
    """One row per (policy, budget) with the ``simulate`` metrics."""
    policies = policies or default_policies(scored)
    rows = [{"policy": name, "budget": b, **simulate(scored, pol, b, reviewer_accuracy, seed)}
            for name, pol in policies.items() for b in budgets]
    return pd.DataFrame(rows)


def tune_weight(calibration, budget, weights=(0.0, 0.25, 0.5, 1.0, 2.0)):
    """Pick the disagreement weight with the best recall on a labeled calibration frame (never
    the test frame). Ties go to the smaller weight, i.e. closer to the baseline."""
    recall = {w: simulate(calibration, lambda s, b: joint_uncertainty(s, b, weight=w), budget)["recall"]
              for w in weights}
    return max(weights, key=lambda w: (recall[w], -w))


def dollars_averted(fake_streams_caught, pool, legit_streams, cover_streams=0):
    """Dilution averted by catching ``fake_streams_caught`` campaign plays (``dilution`` formula)."""
    return dilution(pool, legit_streams, fake_streams_caught, cover_streams)
