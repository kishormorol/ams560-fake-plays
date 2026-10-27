import pytest

from fakeplays.discriminator import FEATURES, discriminate, features
from fakeplays.inject import inject


def test_features_are_complete_and_aligned(real):
    labeled = inject(real, "medium", n_campaigns=3, streams_per_campaign=300, seed=0)
    X = features(labeled)
    assert list(X.columns) == FEATURES
    assert X.index.equals(labeled.index)
    assert not X.isna().any().any()


def test_crude_campaigns_are_easy_to_separate(real):
    labeled = inject(real, "crude", n_campaigns=6, streams_per_campaign=300, seed=0)
    result = discriminate(labeled, seed=0, test_size=0.5)
    assert result["average_precision"] > 0.95
    assert 0 < result["test_injected"] < result["test_plays"]


def test_needs_both_classes(real):
    with pytest.raises(ValueError):
        discriminate(real.assign(is_injected=False))


def test_single_feature_uses_the_same_split(real):
    from fakeplays.discriminator import features
    labeled = inject(real, "crude", n_campaigns=6, streams_per_campaign=300, seed=0)
    X = features(labeled)
    full = discriminate(labeled, seed=1, test_size=0.5, X=X)
    one = discriminate(labeled, seed=1, test_size=0.5, columns=["hour"], X=X)
    assert one["test_plays"] == full["test_plays"] and one["test_injected"] == full["test_injected"]
    assert discriminate(labeled, seed=1, test_size=0.5) == full
