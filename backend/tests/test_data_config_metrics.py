"""FR-02 (configuration), FR-03 (snapshots), FR-04 (quality), FR-13 (metrics), NFR-08 (limits)."""

import datetime as dt
import os
import stat

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from stochtrade.config import ExperimentConfig, feasibility
from stochtrade.data import SnapshotStore, SyntheticProvider, build_panel, validate
from stochtrade.metrics import binomial_p_value, block_indices, bootstrap_ci, brier_scores, brier_skill
from stochtrade.states import make_periods

D0, D1 = dt.date(2010, 1, 4), dt.date(2010, 12, 31)


# ----------------------------------------------------------------------------- FR-02 / NFR-08 / NFR-04-C
def test_fr02a_invalid_values_rejected_per_field():
    with pytest.raises(ValidationError) as e:
        ExperimentConfig(symbols=("SPY", "TLT", "GLD", "QQQ", "IWM"), order=0, period=64, gross=1.5)
    fields = {err["loc"][0] for err in e.value.errors()}
    assert {"symbols", "order", "period", "gross"} <= fields
    with pytest.raises(ValidationError, match="start date must be before end date"):
        ExperimentConfig(start=dt.date(2020, 1, 1), end=dt.date(2010, 1, 1))


def test_fr02b_feasibility_preview():
    f = feasibility(ExperimentConfig(), 5290)
    assert (f["contexts"], f["next_states"], round(f["expected_per_context"])) == (9, 9, 588) and not f["warning"]
    f = feasibility(ExperimentConfig(order=2), 5290)
    assert f["contexts"] == 81 and f["warning"]
    f = feasibility(ExperimentConfig(categories=2, order=2), 5290)
    assert f["contexts"] == 16 and round(f["expected_per_context"]) == 331 and not f["warning"]
    f3 = feasibility(ExperimentConfig(symbols=("SPY", "TLT", "GLD")), 3775)
    assert f3["contexts"] == 27 and round(f3["expected_per_context"]) == 140


@pytest.mark.parametrize("bad", [
    {"symbols": ("SPY", "XYZ")}, {"symbols": ("SPY",)}, {"symbols": ("SPY", "SPY")},
    {"categories": 6}, {"risk_free": float("nan")}, {"budget": float("inf")}, {"name": "x" * 121},
    {"boundary_method": "fixed"}, {"boundary_method": "fixed", "thresholds": (0.01, -0.01)},
    {"thresholds": (-0.005, 0.005)}, {"n_floor": 200}, {"start": dt.date(1980, 1, 1)},
])
def test_invalid_inputs_rejected(bad):
    with pytest.raises(ValidationError):
        ExperimentConfig(**bad)


def test_config_hash_stable_and_sensitive():
    assert ExperimentConfig().config_hash() == ExperimentConfig().config_hash()
    assert ExperimentConfig().config_hash() != ExperimentConfig(categories=2).config_hash()
    assert ExperimentConfig(symbols=["spy", " tlt "]).symbols == ("SPY", "TLT")


# ----------------------------------------------------------------------------- FR-03 snapshots
def test_fr03a_snapshot_metadata_and_reuse_without_provider(tmp_path):
    store, prov = SnapshotStore(tmp_path), SyntheticProvider()
    snap = store.create(prov, ["SPY", "TLT"], D0, D1)
    for key in ("id", "provider", "retrieved_at", "symbols", "coverage", "adjustment_policy", "terms_url", "sha256"):
        assert snap.manifest[key]
    assert prov.calls == 1
    again = store.get(snap.id)                 # a run naming the snapshot does not contact the provider
    assert prov.calls == 1 and len(again.prices) == snap.manifest["rows"]
    assert not os.stat(snap.path / "prices.csv").st_mode & stat.S_IWUSR   # stored read-only


def test_fr03b_refresh_creates_new_snapshot(tmp_path):
    store = SnapshotStore(tmp_path)
    a = store.create(SyntheticProvider(), ["SPY", "TLT"], D0, D1)
    b = store.create(SyntheticProvider(), ["SPY", "TLT"], D0, D1)
    assert a.id != b.id and store.get(a.id).manifest == a.manifest and store.latest() == b.id


def test_fr03c_late_start_reported(tmp_path):
    snap = SnapshotStore(tmp_path).create(SyntheticProvider(start_offsets={"TLT": 30}), ["SPY", "TLT"], D0, D1)
    late = snap.manifest["late_starts"]
    assert len(late) == 1 and late[0]["symbol"] == "TLT" and late[0]["first_available"] > "2010-02-01"


def test_snapshot_integrity_check(tmp_path):
    store = SnapshotStore(tmp_path)
    snap = store.create(SyntheticProvider(), ["SPY", "TLT"], D0, D1)
    p = snap.path / "prices.csv"
    os.chmod(p, stat.S_IWUSR | stat.S_IRUSR)
    p.write_text(p.read_text().replace("SPY", "SPX", 1))
    with pytest.raises(ValueError, match="integrity"):
        store.get(snap.id)


# ----------------------------------------------------------------------------- FR-04 quality
def _prices():
    return SyntheticProvider(seed=4).fetch(["SPY", "TLT"], D0, D1)


def test_fr04a_report_lists_duplicate_non_positive_and_missing():
    df = _prices()
    dup = df[(df.symbol == "SPY") & (df.date == "2010-03-01")]
    df = pd.concat([df, dup])
    df.loc[(df.symbol == "TLT") & (df.date == "2010-04-01"), "close"] = 0.0
    df = df[~((df.symbol == "SPY") & (df.date == "2010-05-03"))]
    rep = validate(df)
    assert {"symbol": "SPY", "date": "2010-03-01"} in rep.duplicates
    assert {"symbol": "TLT", "date": "2010-04-01"} in rep.non_positive
    assert {"symbol": "SPY", "date": "2010-05-03"} in rep.missing


def test_fr04b_missing_observation_is_never_filled():
    df = _prices()
    df = df[~((df.symbol == "SPY") & (df.date == "2010-05-03"))]
    panel = build_panel(df, ("SPY", "TLT"))
    i = int(np.where(panel.dates == np.datetime64("2010-05-03"))[0][0])
    assert not panel.valid[i] and np.isnan(panel.adj_open[i]).all()
    assert "2010-05-03" in panel.report.excluded_sessions


def test_fr04c_effective_start_is_latest_first_date():
    df = SyntheticProvider(start_offsets={"TLT": 15}).fetch(["SPY", "TLT"], D0, D1)
    panel = build_panel(df, ("SPY", "TLT"))
    assert panel.report.effective_start == df[df.symbol == "TLT"].date.min().date().isoformat()
    assert str(panel.dates[0]) == panel.report.effective_start


def test_fr04d_period_with_an_invalid_asset_has_no_state():
    df = _prices()
    df.loc[(df.symbol == "TLT") & (df.date == "2010-06-01"), "open"] = -1.0
    panel = build_panel(df, ("SPY", "TLT"))
    periods = make_periods(panel, 1)
    i = int(np.where(panel.dates == np.datetime64("2010-06-01"))[0][0])
    touching = [q for q in range(periods.Q) if periods.start[q] <= i <= periods.start[q] + 1]
    assert touching and all(not periods.valid[q] for q in touching)
    assert {"symbol": "TLT", "date": "2010-06-01"} in panel.report.non_positive


# ----------------------------------------------------------------------------- FR-13 metrics
def test_fr13a_brier_and_skill():
    P = np.array([[0.5, 0.3, 0.2], [0.2, 0.2, 0.6]])
    bs = brier_scores(P, np.array([0, 2]))
    assert round(bs.mean(), 2) == 0.31
    ref = brier_scores(np.full((2, 3), 1 / 3), np.array([0, 2]))
    assert round(ref.mean(), 4) == 0.6667 and round(brier_skill(bs, ref), 3) == 0.535


def test_fr13b_binomial_test():
    assert round(binomial_p_value(31, 58), 3) == 0.694


def test_fr13c_bootstrap_reproducible_with_seed():
    r = np.random.default_rng(0).normal(0, 0.01, 500)
    stat = lambda x: x.mean()
    assert bootstrap_ci(stat, [r], 21, 500, seed=7) == bootstrap_ci(stat, [r], 21, 500, seed=7)
    assert bootstrap_ci(stat, [r], 21, 500, seed=7) != bootstrap_ci(stat, [r], 21, 500, seed=8)
    idx = block_indices(100, 21, 3, seed=1)
    assert idx.shape == (3, 100) and (np.diff(idx[0][:21]) == 1).all()


def test_size_of_inconsistent_adjustment_factors_is_reported():
    prices = SyntheticProvider().fetch(["SPY", "TLT"], D0, D1)
    i = prices.index[prices["symbol"] == "TLT"][100]
    prices.loc[i, "adj_close"] *= 1 - 0.0005                      # 5 bps too low on one day
    rep = validate(prices)
    row, = rep.to_dict()["adjustment_summary"]
    assert row["symbol"] == "TLT" and row["issues"] == 1
    assert row["max_bps"] == pytest.approx(5.0, abs=1e-6)
    assert row["max_date"] == prices.loc[i, "date"].date().isoformat()
