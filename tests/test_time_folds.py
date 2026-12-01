"""Tests for make_time_folds(). Run from the repo root with: pytest"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from helpers import make_time_folds  # noqa: E402


@pytest.fixture
def toy():
    """600 purchases over 300 days (two per day), plus two rows with no date."""
    dates = pd.date_range("2020-01-01", periods=300, freq="D").repeat(2)
    df = pd.DataFrame({"purchase_date": dates, "customer_id": np.arange(600) % 50,
                       "repeat_purchase_90d": [0, 1] * 300})
    missing = pd.DataFrame({"purchase_date": [pd.NaT, pd.NaT], "customer_id": [1, 2],
                            "repeat_purchase_90d": [0, 1]})
    return pd.concat([df, missing], ignore_index=True)


def test_number_of_folds(toy):
    assert len(make_time_folds(toy, n_folds=5)) == 5


def test_train_is_always_before_validation(toy):
    for tr, va in make_time_folds(toy):
        assert toy.purchase_date.iloc[tr].max() < toy.purchase_date.iloc[va].min()


def test_gap_is_respected(toy):
    for tr, va in make_time_folds(toy, gap_days=30):
        gap = toy.purchase_date.iloc[va].min() - toy.purchase_date.iloc[tr].max()
        assert gap.days > 30


def test_no_gap_trains_on_everything_before(toy):
    for tr, va in make_time_folds(toy, gap_days=0):
        before = (toy.purchase_date < toy.purchase_date.iloc[va].min()).sum()
        assert len(tr) == before


def test_validation_windows_do_not_overlap_and_move_forward(toy):
    folds = make_time_folds(toy)
    all_val = np.concatenate([va for _, va in folds])
    assert len(all_val) == len(set(all_val))
    starts = [toy.purchase_date.iloc[va].min() for _, va in folds]
    assert starts == sorted(starts)


def test_windows_cover_the_newest_share(toy):
    folds = make_time_folds(toy, val_share=0.5)
    n_val = sum(len(va) for _, va in folds)
    assert abs(n_val / toy.purchase_date.notna().sum() - 0.5) < 0.02
    newest = toy.purchase_date.max()
    assert newest in set(toy.purchase_date.iloc[folds[-1][1]])


def test_windows_have_similar_size(toy):
    sizes = [len(va) for _, va in make_time_folds(toy)]
    assert max(sizes) - min(sizes) <= 4


def test_missing_dates_are_in_no_fold(toy):
    nat = set(np.flatnonzero(toy.purchase_date.isna()))
    for tr, va in make_time_folds(toy):
        assert nat.isdisjoint(tr) and nat.isdisjoint(va)


def test_same_day_stays_in_one_window(toy):
    for _, va in make_time_folds(toy):
        days = toy.purchase_date.iloc[va].unique()
        assert (toy.purchase_date.isin(days)).sum() == len(va)


def test_positions_not_labels(toy):
    shuffled_index = toy.set_index(np.arange(len(toy)) * 10 + 7)
    a = make_time_folds(toy)
    b = make_time_folds(shuffled_index)
    for (tr_a, va_a), (tr_b, va_b) in zip(a, b):
        assert np.array_equal(tr_a, tr_b) and np.array_equal(va_a, va_b)


def test_deterministic(toy):
    for (tr_a, va_a), (tr_b, va_b) in zip(make_time_folds(toy), make_time_folds(toy)):
        assert np.array_equal(tr_a, tr_b) and np.array_equal(va_a, va_b)


@pytest.mark.parametrize("kwargs", [{"n_folds": 1}, {"val_share": 0}, {"val_share": 1}, {"gap_days": -1}])
def test_bad_arguments(toy, kwargs):
    with pytest.raises(ValueError):
        make_time_folds(toy, **kwargs)


def test_needs_datetime(toy):
    with pytest.raises(TypeError):
        make_time_folds(toy.assign(purchase_date=toy.purchase_date.astype(str)))
