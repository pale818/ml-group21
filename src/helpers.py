"""Shared constants, data loading and the time-ordered validation folds."""

from pathlib import Path

import numpy as np
import pandas as pd

# Paths are built from the repo root, never from a personal folder.
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"

TARGET = "repeat_purchase_90d"
DATE_COL = "purchase_date"
RANDOM_STATE = 42

# The target looks 90 days ahead of each purchase.
TARGET_HORIZON_DAYS = 90


def load_data(data_dir: Path = DATA_DIR):
    """Load the raw competition files.

    Args:
        data_dir: Folder containing train.csv, test.csv, clientes.csv and
            sample_submission.csv.

    Returns:
        Tuple (train, test, clientes, sample) of DataFrames. ``purchase_date`` is
        parsed as a datetime; unparseable or empty dates become NaT.
    """
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    clientes = pd.read_csv(data_dir / "clientes.csv")
    sample = pd.read_csv(data_dir / "sample_submission.csv")
    for df in (train, test):
        df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
    return train, test, clientes, sample


def make_time_folds(
    df: pd.DataFrame,
    n_folds: int = 5,
    val_share: float = 0.5,
    gap_days: int = TARGET_HORIZON_DAYS,
    date_col: str = DATE_COL,
):
    """Build time-ordered validation folds (expanding window with a gap).

    The newest ``val_share`` of dated rows is cut into ``n_folds`` consecutive
    validation windows of about equal size. For each window, the training part
    is every row dated more than ``gap_days`` before the window starts, so a
    model never trains on the future (temporal leakage) and no training label
    looks into the validation window (the target looks 90 days ahead).

    Windows are cut on dates, not row positions, so all purchases on the same
    day land in the same window. Rows with a missing date cannot be placed in
    time and are left out of every fold.

    The folds are deterministic (no shuffling), so no random seed is needed.

    The output works directly as the ``cv`` argument of ``cross_validate``,
    ``GridSearchCV`` or ``RandomizedSearchCV``. Pass the same ``df`` (same rows,
    same order) as ``X``, because the folds hold row **positions**.

    Args:
        df: Training DataFrame with a datetime ``date_col``.
        n_folds: Number of validation windows.
        val_share: Share of dated rows (newest first) covered by the windows.
        gap_days: Days before each window whose rows are left out of training.
            Use 0 to switch the gap off.
        date_col: Name of the date column.

    Returns:
        List of ``n_folds`` tuples (train_positions, val_positions), oldest
        window first. Each element is a NumPy array of integer row positions.

    Example:
        >>> train, test, clientes, sample = load_data()
        >>> folds = make_time_folds(train)
        >>> scores = cross_validate(pipeline, X, y, cv=folds, scoring="f1")
    """
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2.")
    if not 0 < val_share < 1:
        raise ValueError("val_share must be between 0 and 1.")
    if gap_days < 0:
        raise ValueError("gap_days cannot be negative.")
    if not pd.api.types.is_datetime64_any_dtype(df[date_col]):
        raise TypeError(f"{date_col} must be a datetime column; use load_data().")

    dates = df[date_col].reset_index(drop=True)
    dated = dates.dropna()

    # Window boundaries: date quantiles over the newest `val_share` of rows,
    # snapped to real purchase days so the same day is never split.
    quantiles = np.linspace(1 - val_share, 1, n_folds + 1)
    edges = [dated[dated >= dated.quantile(q)].min() for q in quantiles[:-1]]
    edges.append(dated.max() + pd.Timedelta(days=1))
    if len(set(edges)) != len(edges):
        raise ValueError("Too many folds for the number of distinct dates.")

    gap = pd.Timedelta(days=gap_days)
    folds = []
    for start, end in zip(edges[:-1], edges[1:]):
        val_mask = (dates >= start) & (dates < end)
        train_mask = dates < start - gap
        folds.append((np.flatnonzero(train_mask), np.flatnonzero(val_mask)))
    return folds


def describe_folds(df: pd.DataFrame, folds, target: str = TARGET, date_col: str = DATE_COL) -> pd.DataFrame:
    """Summarise time folds: periods, sizes, positive rate and known customers.

    Args:
        df: The DataFrame the folds were built on (same rows, same order).
        folds: Output of ``make_time_folds``.
        target: Name of the binary target column.
        date_col: Name of the date column.

    Returns:
        DataFrame with one row per fold.
    """
    frame = df.reset_index(drop=True)
    rows = []
    for k, (tr, va) in enumerate(folds, start=1):
        train_part, val_part = frame.iloc[tr], frame.iloc[va]
        rows.append({
            "fold": k,
            "train_from": train_part[date_col].min().date(),
            "train_to": train_part[date_col].max().date(),
            "val_from": val_part[date_col].min().date(),
            "val_to": val_part[date_col].max().date(),
            "n_train": len(train_part),
            "n_val": len(val_part),
            "train_positive_rate": round(train_part[target].mean(), 3),
            "val_positive_rate": round(val_part[target].mean(), 3),
            "val_rows_known_customer": round(
                val_part["customer_id"].isin(train_part["customer_id"]).mean(), 3),
        })
    return pd.DataFrame(rows).set_index("fold")

