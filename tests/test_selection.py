"""Tests for the feature-selection classes. Run from the repo root with: pytest"""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import pointbiserialr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from selection import FamilyVote, RelevanceRedundancyFilter, relevance  # noqa: E402


@pytest.fixture
def toy():
    """Columns: 0 strong signal, 1 weaker signal, 2 near-copy of 0 (slightly weaker),
    3 informative 0/1 column, 4 constant, 5-24 pure noise."""
    rng = np.random.default_rng(0)
    n = 1500
    a, b = rng.normal(size=n), rng.normal(size=n)
    flag = rng.integers(0, 2, n)
    y = (1.5 * a + 0.7 * b + 0.8 * flag + rng.normal(size=n) > 0.4).astype(int)
    copy = a + 0.05 * rng.normal(size=n)
    X = np.column_stack([a, b, copy, flag, np.ones(n), rng.normal(size=(n, 20))])
    return X, y


def test_relevance_matches_point_biserial_and_handles_constants(toy):
    X, y = toy
    scores, p = relevance(X, y)
    assert scores[0] == pytest.approx(abs(pointbiserialr(y, X[:, 0]).statistic))
    assert scores[4] == 0 and p[4] == 1


def test_filter_keeps_stronger_copy_and_binary_drops_noise_and_constant(toy):
    X, y = toy
    kept = RelevanceRedundancyFilter().fit(X, y).get_support()
    assert kept[0] and not kept[2]      # the stronger of the two copies
    assert kept[1] and kept[3]          # weaker signal and the 0/1 column survive
    assert not kept[4]                  # constant
    assert kept[5:].sum() <= 1          # Bonferroni: noise almost never passes


def test_l1_penalty_controls_width(toy):
    X, y = toy
    narrow = FamilyVote(n_wrapper=3, l1_C=0.005, random_state=0).fit(X, y).votes_["embedded"].sum()
    wide = FamilyVote(n_wrapper=3, l1_C=1.0, random_state=0).fit(X, y).votes_["embedded"].sum()
    assert narrow < wide


def test_vote_keeps_signal_drops_noise(toy):
    X, y = toy
    vote = FamilyVote(n_wrapper=4, l1_C=0.05, random_state=0).fit(X, y)
    kept = vote.get_support()
    assert kept[0] and kept[1] and kept[3]
    assert not kept[4] and not kept[5:].any()
    assert list(vote.votes_.columns) == ["filter", "wrapper", "embedded"]
    assert (vote.votes_.sum(axis=1).to_numpy()[kept] >= 2).all()


def test_vote_transform_width(toy):
    X, y = toy
    vote = FamilyVote(n_wrapper=4, random_state=0).fit(X, y)
    assert vote.transform(X).shape[1] == vote.get_support().sum()
