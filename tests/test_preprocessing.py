"""Tests for the preprocessing (src/preprocessing.py). Run from the repo root with: pytest"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from helpers import TARGET, load_data  # noqa: E402
from preprocessing import (CATEGORICAL, CLIENTES_COLS, NUMERIC, add_features,  # noqa: E402
                           blank_impossible, build_preprocessor, clientes_codes, join_clientes)

TRAIN, TEST, CLIENTES, SAMPLE = load_data()
DATA = TRAIN[TRAIN.purchase_date.notna()].reset_index(drop=True)
X, Y = DATA.drop(columns=[TARGET]), DATA[TARGET]


def frame(**overrides):
    """One valid toy row; keyword arguments overwrite single values."""
    row = {c: 1.0 for c in NUMERIC} | {c: "A" for c in CATEGORICAL}
    row.update(prior_min_purchase_value=10.0, prior_max_purchase_value=50.0, prior_mean_purchase_value=20.0,
               prior_total_spend=500.0, prior_purchase_count=25.0, spend_365d=100.0)
    row.update(overrides)
    return pd.DataFrame([row])


# ---------------------------------------------------------------- domain rules
def test_valid_row_is_unchanged():
    row = frame()
    pd.testing.assert_frame_equal(blank_impossible(row), row)


def test_domain_rules_blank_impossible_values():
    assert np.isnan(blank_impossible(frame(days_since_previous_purchase=-4))["days_since_previous_purchase"][0])
    assert np.isnan(blank_impossible(frame(spend_365d=1e9))["spend_365d"][0])
    assert np.isnan(blank_impossible(frame(Custo=-3.0))["Custo"][0])
    assert np.isnan(blank_impossible(frame(spend_365d=800.0))["spend_365d"][0])


def test_random_noise_may_be_negative():
    assert blank_impossible(frame(random_noise=-1.5))["random_noise"][0] == -1.5


def test_mean_is_recomputed_from_total_and_count():
    for bad in (900.0, -885.1, 1e9, np.nan):           # inflated, sign-flipped, placeholder, missing
        assert blank_impossible(frame(prior_mean_purchase_value=bad))["prior_mean_purchase_value"][0] == 20.0


def test_first_purchase_keeps_missing_mean():
    out = blank_impossible(frame(prior_purchase_count=0.0, prior_total_spend=0.0, prior_mean_purchase_value=np.nan))
    assert np.isnan(out["prior_mean_purchase_value"][0])


# ---------------------------------------------------------------- clientes join
def test_clientes_codes_keep_only_the_code():
    codes = clientes_codes(CLIENTES)
    assert list(codes.columns) == ["customer_id", *CLIENTES_COLS]
    assert codes["country_or_region"].str.fullmatch(r"CT\d+").all()


def test_join_keeps_rows_order_and_index():
    shuffled = TEST.sample(frac=1, random_state=0)
    joined = join_clientes(shuffled, clientes_codes(CLIENTES))
    assert len(joined) == len(shuffled)
    assert joined.index.equals(shuffled.index)
    assert (joined["ID"].to_numpy() == shuffled["ID"].to_numpy()).all()


# ---------------------------------------------------------------- the pipeline
def test_unseen_levels_and_binary_flags():
    train = pd.concat([frame(), frame(**{"payment_type": "B", "days_since_previous_purchase": np.nan})] * 30,
                      ignore_index=True)
    prep = build_preprocessor(use_clientes=False).fit(train, np.arange(len(train)) % 2)
    out = pd.DataFrame(prep.transform(frame(payment_type="NEW")), columns=prep.get_feature_names_out())
    assert out.shape[1] == len(prep.get_feature_names_out())
    flag = out["missingindicator_days_since_previous_purchase"]
    assert set(flag) <= {0.0, 1.0}


def test_train_and_test_same_columns_no_missing():
    prep = build_preprocessor(use_clientes=True, use_features=True).fit(X, Y)
    out_train, out_test = prep.transform(X), prep.transform(TEST)
    assert out_train.shape[1] == out_test.shape[1] == len(prep.get_feature_names_out())
    assert len(out_test) == len(SAMPLE) == 986
    assert not np.isnan(out_train).any() and not np.isnan(out_test).any()


def test_nothing_is_learned_from_test():
    """Fitted steps depend only on the rows passed to fit: changing test changes nothing learned."""
    prep = build_preprocessor().fit(X, Y)
    imputer = prep.named_steps["columns"].named_transformers_["num"][0]
    medians_before = imputer.statistics_.copy()
    prep.transform(TEST.assign(**{"Total Bruto": 1e6}))
    assert np.array_equal(imputer.statistics_, medians_before)


def test_features_are_safe_on_zero_denominators():
    row = blank_impossible(DATA.head(1)).assign(prior_mean_gap_days=0.0, purchase_count_365d=0.0)
    out = add_features(row)
    assert np.isnan(out["overdue_ratio"]).all() and np.isnan(out["recent_share_90_365"]).all()


# ---------------------------------------------------------------- project additions
def test_exclude_removes_columns_and_their_flags():
    excluded = ["spend_365d", "payment_type", "island"]
    names = build_preprocessor(clientes=CLIENTES, exclude=excluded).fit(X, Y).get_feature_names_out()
    assert not any(n == c or n.startswith(c + "_") or n.endswith(c) for n in names for c in excluded)


def test_fitted_preprocessor_can_be_saved_and_reloaded(tmp_path):
    import joblib
    fitted = build_preprocessor(clientes=CLIENTES).fit(X, Y)
    joblib.dump(fitted, tmp_path / "prep.joblib")
    reloaded = joblib.load(tmp_path / "prep.joblib")
    assert np.allclose(fitted.transform(TEST), reloaded.transform(TEST))
