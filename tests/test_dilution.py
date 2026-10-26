import pytest

from fakeplays.dilution import dilution, dilution_report, payouts
from fakeplays.inject import inject


def test_formula_values_and_boundaries():
    assert dilution(1000, 900, 100) == pytest.approx(100.0)  # P f / (S + f)
    assert dilution(1000, 900, 50, cover_streams=50) == pytest.approx(50.0)
    assert dilution(1000, 900, 0) == 0
    assert dilution(1000, 0, 10) == pytest.approx(1000.0)  # only fake plays: all of the pool
    with pytest.raises(ValueError):
        dilution(1000, 0, 0)
    with pytest.raises(ValueError):
        dilution(1000, 10, -1)


def test_payouts_split_the_whole_pool(real):
    shares = payouts(real, 500.0)
    assert shares.sum() == pytest.approx(500.0)


@pytest.mark.parametrize("level", ["crude", "subtle"])
def test_report_matches_direct_payout(real, level):
    labeled = inject(real, level, n_campaigns=3, streams_per_campaign=300, seed=0)
    report = dilution_report(labeled, rate=0.004)
    assert len(report) == 3
    assert report["pool_usd"].to_numpy() == pytest.approx(0.004 * len(real))
    assert report["dilution_usd"].to_numpy() == pytest.approx(report["check_usd"].to_numpy())
    assert (report["dilution_usd"] > 0).all()
