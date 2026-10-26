import numpy as np
import pandas as pd
import pytest

from fakeplays.dilution import dilution
from fakeplays.review import (compare, default_policies, dollars_averted, joint_uncertainty,
                              joint_uncertainty_auto, simulate, top_combined, top_expected_value,
                              tune_weight)

POLICIES = [top_combined, top_expected_value, joint_uncertainty, joint_uncertainty_auto]


def frame(pb, pt, label, fake=None, seed=0):
    """A scored frame with p_combined the mean of the two signals."""
    rng = np.random.default_rng(seed)
    pb, pt, label = np.asarray(pb, float), np.asarray(pt, float), np.asarray(label, bool)
    fake = np.where(label, rng.integers(100, 1000, len(label)), 0) if fake is None else fake
    return pd.DataFrame({"user_id": [f"u{i}" for i in range(len(label))], "month": "2008-09",
                         "label": label, "fake_streams": fake, "p_behavioral": pb, "p_textual": pt,
                         "p_combined": (pb + pt) / 2, "plays": rng.integers(50, 5000, len(label))})


@pytest.fixture
def mixed():
    """200 accounts, 30 bots, noisy but informative signals."""
    rng = np.random.default_rng(3)
    label = rng.random(200) < 0.15
    noise = lambda: rng.normal(0, 0.2, 200)
    return frame((0.3 + 0.4 * label + noise()).clip(0, 1), (0.3 + 0.4 * label + noise()).clip(0, 1), label)


def disagree(n_real=100, n_bot=20, seed=0):
    """Half the bots fool the behavioral model, half fool the textual one; a crowd of real
    accounts is mildly suspicious to both. Averaging hides the bots behind the crowd."""
    rng = np.random.default_rng(seed)
    loud = rng.uniform(0.85, 0.99, n_bot)
    quiet = rng.uniform(0.0, 0.15, n_bot)
    half = np.arange(n_bot) < n_bot // 2
    pb = np.r_[np.where(half, loud, quiet), rng.uniform(0.5, 0.7, n_real)]
    pt = np.r_[np.where(half, quiet, loud), rng.uniform(0.5, 0.7, n_real)]
    return frame(pb, pt, np.r_[np.ones(n_bot), np.zeros(n_real)], seed=seed)


@pytest.mark.parametrize("policy", POLICIES)
def test_budget_respected(mixed, policy):
    n = len(mixed)
    for b in [0, 1, 7, 50]:
        reviewed, auto = policy(mixed, b)
        assert len(reviewed) == b and len(set(reviewed)) == b
        assert not set(reviewed) & set(auto)
    assert len(policy(mixed, n + 5)[0]) == n - len(policy(mixed, n + 5)[1])
    assert simulate(mixed, policy, 0)["reviewed"] == 0


def test_everything_reviewed_when_budget_covers_all(mixed):
    for policy in [top_combined, joint_uncertainty]:
        out = simulate(mixed, policy, len(mixed) + 10)
        assert out["reviewed"] == len(mixed) and out["recall"] == 1.0 and out["false_actions"] == 0


def test_negative_budget_rejected(mixed):
    with pytest.raises(ValueError):
        top_combined(mixed, -1)


@pytest.mark.parametrize("policy", [top_combined, joint_uncertainty])
def test_perfect_reviewer_makes_no_false_actions(mixed, policy):
    for b in [5, 40, 200]:
        out = simulate(mixed, policy, b, reviewer_accuracy=1.0, seed=b)
        assert out["false_actions"] == 0 and out["review_false_actions"] == 0


def test_imperfect_reviewer_misses_and_misflags(mixed):
    out = simulate(mixed, top_combined, len(mixed), reviewer_accuracy=0.7, seed=1)
    assert 0 < out["bots_caught"] < out["bots"]
    assert out["review_false_actions"] > 0


@pytest.mark.parametrize("policy", POLICIES)
def test_policies_never_read_labels(mixed, policy):
    before = policy(mixed, 25)
    rng = np.random.default_rng(0)
    altered = mixed.assign(label=rng.permutation(mixed["label"].to_numpy()),
                           fake_streams=rng.integers(0, 10**6, len(mixed)))
    blind = mixed.drop(columns=["label", "fake_streams"])  # reading either would raise KeyError
    for other in [altered, blind]:
        after = policy(other, 25)
        assert list(after[0]) == list(before[0]) and list(after[1]) == list(before[1])


def test_joint_beats_baseline_when_signals_disagree():
    for seed in range(3):
        scored = disagree(seed=seed)
        for b in [10, 20, 30]:
            base = simulate(scored, top_combined, b)["recall"]
            joint = simulate(scored, joint_uncertainty, b)["recall"]
            assert joint >= base + 0.4, (seed, b, base, joint)


def test_joint_roughly_no_worse_when_signals_agree():
    rng = np.random.default_rng(5)
    label = rng.random(300) < 0.1
    p = (0.3 + 0.4 * label + rng.normal(0, 0.15, 300)).clip(0, 1)
    scored = frame(p + rng.normal(0, 0.03, 300), p + rng.normal(0, 0.03, 300), label)
    for b in [10, 30, 60]:
        base = simulate(scored, top_combined, b)["recall"]
        joint = simulate(scored, joint_uncertainty, b)["recall"]
        assert joint >= base - 0.05, (b, base, joint)


def test_auto_flag_counts_its_false_positives():
    scored = frame([0.95, 0.95, 0.95, 0.5, 0.2], [0.95, 0.92, 0.3, 0.5, 0.2], [1, 0, 1, 0, 0])
    out = simulate(scored, joint_uncertainty_auto, 0)
    assert out["reviewed"] == 0 and out["auto_flagged"] == 2
    assert out["bots_caught"] == 1 and out["auto_false_actions"] == 1 and out["false_actions"] == 1


def test_budget_applies_per_period(mixed):
    scored = mixed.assign(period=np.arange(len(mixed)) % 4)
    assert simulate(scored, top_combined, 5)["reviewed"] == 20


def test_compare_is_tidy_and_fake_stream_metrics_agree(mixed):
    out = compare(mixed, [0, 10, 40])
    assert len(out) == len(default_policies(mixed)) * 3
    assert {"policy", "budget", "recall", "stream_recall", "fake_streams_caught",
            "auto_false_actions"} <= set(out.columns)
    assert (out.loc[out["budget"] == 0, "reviewed"] == 0).all()
    assert (out["reviewed"] <= out["budget"]).all()
    assert "top_expected_value" not in default_policies(mixed.drop(columns="plays"))


def test_tune_weight_uses_calibration_frame():
    assert tune_weight(disagree(seed=10), 20) > 0  # disagreement pays on this calibration frame


def test_dollars_averted_reuses_dilution():
    assert dollars_averted(500, 4000.0, 1_000_000) == pytest.approx(dilution(4000.0, 1_000_000, 500))
