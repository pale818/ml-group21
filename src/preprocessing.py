"""Preprocessing: domain rules, the clientes.csv join and the fitted column steps.

Implements the problem log of Notebook 1 (section 17):

- #7, #8  impossible values -> missing; ``prior_mean_purchase_value`` recomputed
          from total and count; ``spend_365d`` above lifetime spend -> missing;
- #19     ``clientes.csv``: left join on ``customer_id``, coarse geography codes only;
- #17     rate features (ratios computed row by row), tested and not kept;
- #10     ``log1p`` on the skewed amounts, counts and day spans;
- #5, #6  median fill + 0/1 missing flag per numeric column;
- #13, #18 one-hot encoding, rare and unseen levels in one "infrequent" column.

The rules, the join, the ratios and ``log1p`` are stateless (nothing is learned
from data), so they cannot leak. The only fitted steps are the imputers, the
scaler and the encoder, and they learn only from the rows passed to ``fit``.
"""

from functools import partial

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from helpers import load_data

# ------------------------------------------------------------------ candidate columns
NUMERIC = [
    "Total a Pagar", "Total Bruto", "Total Liquido", "Total Imp_", "Total Portes",
    "Total Desc_ Global", "Total Desc_ Linha", "Custo", "N_ Detalhes",
    "invoice_count_current_purchase", "days_since_previous_purchase", "customer_tenure_days",
    "prior_purchase_count", "prior_total_spend", "prior_mean_purchase_value",
    "prior_std_purchase_value", "prior_min_purchase_value", "prior_max_purchase_value",
    "prior_mean_gap_days", "prior_std_gap_days", "purchase_count_30d", "spend_30d",
    "purchase_count_90d", "spend_90d", "purchase_count_180d", "spend_180d",
    "purchase_count_365d", "spend_365d", "random_noise",
]
# document_series is not a candidate: it is a period code (homework Notebook 2, section 4.1; project section III.3).
CATEGORICAL = ["payment_type", "salesperson", "commercial_zone", "transport_method", "warehouse"]
# Right-skewed amounts, counts and day spans.
LOG1P = [c for c in NUMERIC if c not in ("invoice_count_current_purchase", "random_noise")]

# ----------------------------------------------------------- domain rules (log #7, #8)
# Amounts, counts and day spans: their domain is [0, inf). random_noise is excluded.
NON_NEGATIVE = [c for c in NUMERIC if c != "random_noise"]
SENTINEL_LIMIT = 1e8


def blank_impossible(df):
    """Domain rules of the problem log (Notebook 1, section 8); stateless.

    1. A value >= 1e8 (placeholder) or below 0 in an amount, count or day span becomes missing.
    2. ``prior_mean_purchase_value`` is recomputed as ``prior_total_spend / prior_purchase_count``
       wherever the customer has a previous purchase. This repairs placeholder, sign-flipped and
       inflated means, and fills means that are missing although the history exists.
    3. ``spend_365d`` larger than the customer's total past spend becomes missing.
    """
    df = df.copy()
    cols = [c for c in NON_NEGATIVE if c in df.columns]
    df[cols] = df[cols].mask((df[cols] < 0) | (df[cols] >= SENTINEL_LIMIT))
    count = df["prior_purchase_count"]
    has_history = count > 0
    df.loc[has_history, "prior_mean_purchase_value"] = (
        df.loc[has_history, "prior_total_spend"] / count[has_history])
    df.loc[df["spend_365d"] > df["prior_total_spend"] + 0.01, "spend_365d"] = np.nan
    return df


# ------------------------------------------------------------------ clientes.csv (log #19)
# Coarse, low-cardinality geography only. The label text after the colon is the same
# for every row ("Land of The Final Version"), so only the code carries information.
CLIENTES_COLS = ["country_or_region", "commercial_region", "island"]


def clientes_codes(clientes):
    """Reduce clientes.csv to customer_id + the three geography codes.

    "Country CT11: Land of The Final Version" -> "CT11"; missing stays missing.
    """
    out = clientes[["customer_id"]].copy()
    for col in CLIENTES_COLS:
        out[col] = clientes[col].str.extract(r"^\S+\s+(\w+):", expand=False)
    assert out["customer_id"].is_unique, "customer_id must be unique in clientes.csv"
    return out


def join_clientes(df, clientes):
    """Left join of the geography codes on customer_id (stateless).

    Keeps the row count and the row order/index of ``df``; customer attributes are
    static, so the join brings no information from the future.
    """
    joined = df.merge(clientes, on="customer_id", how="left", validate="many_to_one")
    assert len(joined) == len(df), "the join changed the number of rows"
    joined.index = df.index
    return joined


# ------------------------------------------------------------------ rate features (log #17)
# Rates instead of cumulative amounts: Notebook 1 (section 13) shows that cumulative
# history columns are much larger in test. Tested in homework Notebook 2 (section 3) and project section III.2, not kept.
NEW_FEATURES = ["overdue_ratio", "purchases_per_year", "recent_share_90_365",
                "discount_rate", "margin_rate", "avg_line_value"]
NEW_LOG1P = ["overdue_ratio", "purchases_per_year", "avg_line_value"]   # >= 0 and right-skewed


def _safe_ratio(num, den):
    """num / den, missing where den is missing or <= 0."""
    return num / den.where(den > 0)


def add_features(df):
    """Six ratios, each computed from columns of the same row (stateless, no leakage).

    Run after blank_impossible(), so impossible values are already missing.
    """
    df = df.copy()
    # Is the customer later than their own usual rhythm? (recency is a top predictor)
    df["overdue_ratio"] = _safe_ratio(df["days_since_previous_purchase"], df["prior_mean_gap_days"])
    # Purchase frequency per year of tenure: a rate, so it does not grow with calendar time
    df["purchases_per_year"] = _safe_ratio(df["prior_purchase_count"], df["customer_tenure_days"] / 365.25)
    # Share of the last year's purchases that fell in the last 90 days
    df["recent_share_90_365"] = _safe_ratio(df["purchase_count_90d"], df["purchase_count_365d"])
    # Price sensitivity of the current purchase
    df["discount_rate"] = _safe_ratio(df["Total Desc_ Linha"] + df["Total Desc_ Global"], df["Total Bruto"])
    # Profitability; Custo is 0 in ~7.5% of rows, tiny net values give extreme ratios -> clip
    df["margin_rate"] = _safe_ratio(df["Total Liquido"] - df["Custo"], df["Total Liquido"]).clip(-1, 1)
    # Basket composition (N_ Detalhes >= 1 always)
    df["avg_line_value"] = _safe_ratio(df["Total Liquido"], df["N_ Detalhes"])
    return df


# ------------------------------------------------------------------------- the pipeline
def _log1p(df, columns):
    """log1p on the given columns (stateless)."""
    df = df.copy()
    df[columns] = np.log1p(df[columns])
    return df


def _append_names(transformer, input_features, extra=()):
    """feature_names_out for a step that appends columns, so get_feature_names_out() works."""
    return np.asarray(list(input_features) + list(extra), dtype=object)


def _names_plus(extra):
    """A named function instead of a lambda, so the fitted pipeline can be saved with joblib."""
    return partial(_append_names, extra=tuple(extra))


def build_preprocessor(use_clientes=True, use_features=False, clientes=None, exclude=()):
    """Domain rules -> [clientes join] -> [rate features] -> log1p -> impute/scale, flags, one-hot.

    Raw train/test columns in, numeric matrix out. The defaults are the final choice
    of homework Notebook 2, section 3 (project section III.2): the clientes join is kept, the rate features are not.

    Args:
        use_clientes: join the coarse geography codes from clientes.csv (log #19).
        use_features: add the six rate features (log #17). Tested, not kept.
        clientes: the raw clientes DataFrame; loaded from data/raw if None.
        exclude: candidate columns to leave out (used by the ablation study only).

    Returns:
        An unfitted sklearn Pipeline. Fit it on training rows only.
    """
    numeric, categorical, log_cols = list(NUMERIC), list(CATEGORICAL), list(LOG1P)
    steps = [("domain", FunctionTransformer(blank_impossible, feature_names_out="one-to-one"))]

    if use_clientes:
        if clientes is None:
            clientes = load_data()[2]
        steps.append(("clientes", FunctionTransformer(
            join_clientes, kw_args={"clientes": clientes_codes(clientes)},
            feature_names_out=_names_plus(CLIENTES_COLS))))
        categorical += CLIENTES_COLS

    if use_features:
        steps.append(("features", FunctionTransformer(
            add_features, feature_names_out=_names_plus(NEW_FEATURES))))
        numeric += NEW_FEATURES
        log_cols += NEW_LOG1P

    numeric = [c for c in numeric if c not in exclude]
    categorical = [c for c in categorical if c not in exclude]
    log_cols = [c for c in log_cols if c not in exclude]

    steps += [
        ("log1p", FunctionTransformer(_log1p, kw_args={"columns": log_cols}, feature_names_out="one-to-one")),
        ("columns", ColumnTransformer([
            # Fitted on the training rows: medians, means and standard deviations.
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            # 0/1 flag per numeric column that has gaps in the training rows.
            ("missing", MissingIndicator(features="missing-only"), numeric),
            # Fitted on the training rows: the list of levels; levels below 1% and unseen
            # levels share one "infrequent" column, so no level is dropped.
            ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                                  OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                min_frequency=0.01, sparse_output=False)),
             categorical),
        ], verbose_feature_names_out=False)),
    ]
    return Pipeline(steps)
