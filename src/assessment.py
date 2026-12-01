"""Model assessment on the time folds: fold matrices, tuning, the decision rule, comparisons.

Preprocessing and feature selection are fitted once per fold and their output is
reused for every model setting (the "cached schema" of the Week 5 practical). Every
fit still uses only the training part of its fold.
"""

from itertools import product

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import f1_score, roc_auc_score

CUTOFFS = np.round(np.arange(0.20, 0.701, 0.05), 2)


def fold_matrices(steps, X, y, folds):
    """Fit ``steps`` (preprocessing + selection) on each fold's training rows.

    Returns one dict per fold with the transformed training and validation
    matrices, their targets and the fitted steps.
    """
    out = []
    for tr, va in folds:
        fitted = clone(steps).fit(X.iloc[tr], y.iloc[tr])
        out.append({"X_train": fitted.transform(X.iloc[tr]), "y_train": y.iloc[tr].to_numpy(),
                    "X_val": fitted.transform(X.iloc[va]), "y_val": y.iloc[va].to_numpy(),
                    "steps": fitted})
    return out


def settings(grid):
    """All combinations of a parameter grid, as a list of dicts."""
    keys = list(grid)
    return [dict(zip(keys, values)) for values in product(*grid.values())]


def _fit_one(model, params, fold):
    fitted = clone(model).set_params(**params).fit(fold["X_train"], fold["y_train"])
    return fitted.predict_proba(fold["X_val"])[:, 1], fitted.predict_proba(fold["X_train"])[:, 1]


def score_settings(search, matrices, n_jobs=-1):
    """Validation and training probabilities of every model setting on every fold.

    Args:
        search: {model name: (estimator, parameter grid)}.
        matrices: output of ``fold_matrices``.

    Returns:
        dict {(model name, setting index): {"params", "val", "train"}}; "val" and
        "train" are lists with one probability array per fold.
    """
    jobs = [(name, i, model, params, k)
            for name, (model, grid) in search.items()
            for i, params in enumerate(settings(grid))
            for k in range(len(matrices))]
    results = Parallel(n_jobs=n_jobs)(delayed(_fit_one)(model, params, matrices[k])
                                      for _, _, model, params, k in jobs)
    table = {}
    for (name, i, _, params, k), (val, train) in zip(jobs, results):
        entry = table.setdefault((name, i), {"params": params, "val": [None] * len(matrices),
                                             "train": [None] * len(matrices)})
        entry["val"][k], entry["train"][k] = val, train
    return table


def f1_by_cutoff(probabilities, matrices, fold_ids, cutoffs=CUTOFFS):
    """Array [fold, cutoff] of validation F1 for the folds in ``fold_ids``."""
    return np.array([[f1_score(matrices[k]["y_val"], probabilities[k] >= c) for c in cutoffs]
                     for k in fold_ids])


def tune(table, matrices, fold_ids, cutoffs=CUTOFFS):
    """For every model: the setting and cutoff with the highest mean F1 on ``fold_ids``.

    Returns:
        dict {model name: {"params", "cutoff", "key", "fold_f1" (array over fold_ids)}}.
    """
    best = {}
    for (name, i), entry in table.items():
        grid = f1_by_cutoff(entry["val"], matrices, fold_ids, cutoffs)
        j = int(np.argmax(grid.mean(axis=0)))
        if name not in best or grid[:, j].mean() > best[name]["fold_f1"].mean():
            best[name] = {"params": entry["params"], "cutoff": float(cutoffs[j]),
                          "key": (name, i), "fold_f1": grid[:, j]}
    return best


def one_se_choice(fold_f1, simplicity):
    """One-standard-error rule on paired fold differences.

    Args:
        fold_f1: {model name: array of fold F1}.
        simplicity: model names from simplest to most complex.

    Returns:
        (leader, models within one SE of the leader, chosen model).
    """
    leader = max(fold_f1, key=lambda m: fold_f1[m].mean())
    equal = []
    for m in fold_f1:
        d = fold_f1[m] - fold_f1[leader]
        se = d.std(ddof=1) / np.sqrt(len(d)) if m != leader else 0.0
        if d.mean() >= -se:
            equal.append(m)
    return leader, equal, min(equal, key=simplicity.index)


def paired_comparison(scores_a, scores_b, folds):
    """Paired comparison of two score vectors on the same folds.

    Returns the mean difference (a − b), its standard error, the folds won by a,
    and the p-value of the corrected resampled t-test (Nadeau & Bengio, 2003, as in
    the lecture): the variance is inflated by (1/k + n_val/n_train).
    """
    d = np.asarray(scores_a) - np.asarray(scores_b)
    k = len(d)
    ratio = np.mean([len(va) / len(tr) for tr, va in folds])
    t = d.mean() / np.sqrt((1 / k + ratio) * d.var(ddof=1))
    return {"mean difference": d.mean(), "SE": d.std(ddof=1) / np.sqrt(k),
            "folds won": f"{(d > 0).sum()} of {k}",
            "p (corrected t-test)": 2 * stats.t.sf(abs(t), df=k - 1)}


def forward_estimate(table, matrices, simplicity, first=2, cutoffs=CUTOFFS):
    """Run the whole choice procedure forward in time.

    For each fold k from ``first`` on (0-based), tune and choose using only the
    folds before k, then score the chosen model at its chosen cutoff on fold k.

    Returns:
        DataFrame with one row per scored fold.
    """
    rows = []
    for k in range(first, len(matrices)):
        earlier = list(range(k))
        best = tune(table, matrices, earlier, cutoffs)
        _, _, chosen = one_se_choice({m: b["fold_f1"] for m, b in best.items()}, simplicity)
        b = best[chosen]
        probabilities = table[b["key"]]["val"][k]
        rows.append({"scored fold": k + 1, "chosen on folds": f"1–{k}", "chosen model": chosen,
                     "cutoff": b["cutoff"],
                     "F1": f1_score(matrices[k]["y_val"], probabilities >= b["cutoff"]),
                     "predict-1 F1": f1_score(matrices[k]["y_val"], np.ones(len(probabilities)))})
    return pd.DataFrame(rows).set_index("scored fold")


def auc(probabilities, matrices, part="val"):
    """Mean ROC-AUC over folds for one setting's probabilities."""
    key = "y_val" if part == "val" else "y_train"
    return float(np.mean([roc_auc_score(m[key], p) for m, p in zip(matrices, probabilities)]))
