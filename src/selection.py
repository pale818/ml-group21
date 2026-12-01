"""Feature selection used inside each training fold (Week 4 "vote" strategy).

Three techniques, one per family, each fitted on the training rows of a fold:
- filter: relevance |point-biserial r| with the target (for a 0/1 column this equals
  phi, i.e. Cramér's V of the 2x2 table), kept if significant after a Bonferroni
  correction, then redundancy: skip a column with |r| > ``redundancy`` to a stronger
  column already kept (Week 4 uses 0.70);
- wrapper: RFE with a logistic regression and a fixed number of columns;
- embedded: L1 logistic regression, keeping the coefficients the penalty leaves non-zero.
A column is kept when at least ``minimum`` of the three keep it.

The selector standardises its input internally before the three techniques, so
coefficients of dummies and of measured columns are compared on the same scale.
It does not change the columns it passes on to the model.
"""

import numpy as np
import pandas as pd
from scipy.stats import pointbiserialr
from sklearn.base import BaseEstimator
from sklearn.feature_selection import RFE, SelectFromModel, SelectorMixin
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def relevance(matrix, y):
    """|point-biserial r| of every column with a 0/1 target, and its p-value.

    A constant column gets r = 0 and p = 1.
    """
    matrix = np.asarray(matrix, dtype=float)
    y = np.asarray(y, dtype=int)
    scores, p_values = np.zeros(matrix.shape[1]), np.ones(matrix.shape[1])
    for j in range(matrix.shape[1]):
        col = matrix[:, j]
        if np.all(col == col[0]):
            continue
        r, p = pointbiserialr(y, col)
        scores[j], p_values[j] = abs(r), p
    return scores, p_values


class RelevanceRedundancyFilter(SelectorMixin, BaseEstimator):
    """Keep significant columns (Bonferroni) that are not near-copies of a stronger one."""

    def __init__(self, alpha=0.05, redundancy=0.70):
        self.alpha = alpha
        self.redundancy = redundancy

    def fit(self, X, y):
        matrix = np.asarray(X, dtype=float)
        self.scores_, self.p_values_ = relevance(matrix, y)
        threshold = self.alpha / matrix.shape[1]          # Bonferroni over all columns
        with np.errstate(invalid="ignore", divide="ignore"):
            between = np.nan_to_num(np.abs(np.corrcoef(matrix, rowvar=False)))
        keep = []
        for j in np.argsort(-self.scores_, kind="stable"):   # strongest first
            if self.p_values_[j] >= threshold:
                continue
            if any(between[j, k] > self.redundancy for k in keep):
                continue
            keep.append(int(j))
        self.support_ = np.zeros(matrix.shape[1], dtype=bool)
        self.support_[keep] = True
        return self

    def _get_support_mask(self):
        return self.support_


class FamilyVote(SelectorMixin, BaseEstimator):
    """Keep a column when at least ``minimum`` of filter, wrapper and embedded keep it.

    Args:
        n_wrapper: number of columns RFE keeps.
        l1_C: inverse penalty strength of the L1 logistic regression.
        alpha, redundancy: settings of the filter.
        minimum: votes a column needs (2 of 3, as in Week 4).
    """

    def __init__(self, n_wrapper=20, l1_C=0.05, alpha=0.05, redundancy=0.70, minimum=2,
                 random_state=None):
        self.n_wrapper = n_wrapper
        self.l1_C = l1_C
        self.alpha = alpha
        self.redundancy = redundancy
        self.minimum = minimum
        self.random_state = random_state

    def fit(self, X, y):
        matrix = StandardScaler().fit_transform(np.asarray(X, dtype=float))
        n_columns = matrix.shape[1]
        members = {
            "filter": RelevanceRedundancyFilter(self.alpha, self.redundancy),
            "wrapper": RFE(LogisticRegression(max_iter=3000, random_state=self.random_state),
                           n_features_to_select=min(self.n_wrapper, n_columns), step=5),
            "embedded": SelectFromModel(
                LogisticRegression(l1_ratio=1, solver="liblinear", C=self.l1_C,
                                   max_iter=3000, random_state=self.random_state),
                threshold=1e-8),
        }
        self.votes_ = pd.DataFrame(
            {name: member.fit(matrix, y).get_support() for name, member in members.items()})
        self.support_ = (self.votes_.sum(axis=1) >= self.minimum).to_numpy()
        if not self.support_.any():
            raise ValueError("the vote kept no columns")
        return self

    def _get_support_mask(self):
        return self.support_
