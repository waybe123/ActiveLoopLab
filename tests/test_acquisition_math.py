"""Hand-calculable mathematical verification tests for all acquisition algorithms."""

from __future__ import annotations

import math

import numpy as np
import pytest

from activelooplab import (
    BADGESampling,
    BALDSampling,
    CoreSetSampling,
    DiversitySampling,
    EntropySampling,
    LeastConfidenceSampling,
    MarginSampling,
    QueryByCommittee,
    RandomSampling,
    SklearnAdapter,
)
from activelooplab.acquisition import (
    compute_bald_scores,
    compute_mc_dropout_statistics,
    greedy_k_center_select,
    kmeans_pp_select,
    score_entropy,
    score_jensen_shannon_divergence,
    score_least_confidence,
    score_margin,
    score_prediction_disagreement,
    score_vote_entropy,
)
from activelooplab.datasets import make_redundant_dataset


def test_uncertainty_scoring_exact_math() -> None:
    probs = np.array(
        [
            [0.90, 0.10, 0.00],  # confident
            [0.50, 0.45, 0.05],  # small margin (0.05)
            [1 / 3, 1 / 3, 1 / 3],  # max entropy
            [1.00, 0.00, 0.00],  # deterministic
        ],
        dtype=np.float64,
    )
    # Least confidence (unnormalized): 1 - max_p
    lc_raw = score_least_confidence(probs, normalize=False)
    assert np.allclose(lc_raw, [0.10, 0.50, 2.0 / 3.0, 0.0], atol=1e-6)

    # Margin uncertainty: 1 - (p1 - p2)
    margin_u = score_margin(probs)
    assert np.allclose(margin_u, [0.20, 0.95, 1.00, 0.0], atol=1e-6)

    # Entropy: H(uniform_3) = ln(3), H(deterministic) ~ 0
    ent = score_entropy(probs, normalize=False)
    assert math.isclose(ent[2], math.log(3.0), rel_tol=1e-6)
    assert ent[3] < 1e-8
    ent_norm = score_entropy(probs, normalize=True)
    assert math.isclose(ent_norm[2], 1.0, rel_tol=1e-6)


def test_mc_dropout_and_bald_exact_math() -> None:
    # Sample 0: high aleatoric uncertainty (every pass outputs [0.5, 0.5]) -> BALD MI == 0
    # Sample 1: high epistemic uncertainty (passes disagree [0.99, 0.01] vs [0.01, 0.99]) -> high BALD MI
    mc_probs = np.array(
        [
            [[0.5, 0.5], [0.99, 0.01]],
            [[0.5, 0.5], [0.01, 0.99]],
        ],
        dtype=np.float64,
    )
    stats = compute_mc_dropout_statistics(mc_probs)
    assert math.isclose(stats.predictive_entropy[0], math.log(2.0), rel_tol=1e-6)
    assert math.isclose(stats.expected_entropy[0], math.log(2.0), rel_tol=1e-6)
    assert stats.bald_mutual_info[0] < 1e-9

    expected_h_pass = -(0.99 * math.log(0.99) + 0.01 * math.log(0.01))
    expected_bald_1 = math.log(2.0) - expected_h_pass
    assert math.isclose(stats.bald_mutual_info[1], expected_bald_1, rel_tol=1e-5)
    assert stats.bald_mutual_info[1] > 0.6
    assert np.allclose(compute_bald_scores(mc_probs), stats.bald_mutual_info)


def test_qbc_metrics_exact_math() -> None:
    # 3 members, 2 samples, 2 classes
    # Sample 0: all members predict class 0 -> zero disagreement & zero vote entropy
    # Sample 1: votes = [0, 1, 0] -> 2/3 pairs disagree, vote_dist = [2/3, 1/3]
    member_probs = np.array(
        [
            [[0.9, 0.1], [0.8, 0.2]],
            [[0.85, 0.15], [0.2, 0.8]],
            [[0.95, 0.05], [0.7, 0.3]],
        ],
        dtype=np.float64,
    )
    ve = score_vote_entropy(member_probs)
    assert ve[0] < 1e-9
    expected_ve_1 = -(2 / 3 * math.log(2 / 3) + 1 / 3 * math.log(1 / 3))
    assert math.isclose(ve[1], expected_ve_1, rel_tol=1e-6)

    dis = score_prediction_disagreement(member_probs)
    assert dis[0] == 0.0
    assert math.isclose(dis[1], 2.0 / 3.0, rel_tol=1e-6)

    js = score_jensen_shannon_divergence(member_probs)
    assert js[1] > js[0]


def test_coreset_greedy_k_center_geometry() -> None:
    # 1D points: labeled at [0.0], unlabeled at [1.0, 2.0, 10.0, 5.0]
    # Round 1 farthest from 0 is 10.0 (idx 2).
    # Now centers={0, 10}; distances of remaining: 1->1, 2->2, 5->5 -> Round 2 picks 5.0 (idx 3).
    labeled = np.array([[0.0]], dtype=np.float32)
    unlabeled = np.array([[1.0], [2.0], [10.0], [5.0]], dtype=np.float32)
    chosen, init_scores = greedy_k_center_select(unlabeled, labeled, batch_size=2, metric="euclidean")
    assert chosen.tolist() == [2, 3]
    assert np.allclose(init_scores, [1.0, 2.0, 10.0, 5.0])

    # Cosine metric test
    u_cos = np.array([[1.0, 0.0], [0.0, 1.0], [0.99, 0.1]], dtype=np.float32)
    l_cos = np.array([[1.0, 0.0]], dtype=np.float32)
    c_cos, _ = greedy_k_center_select(u_cos, l_cos, batch_size=1, metric="cosine")
    assert c_cos.tolist() == [1]


def test_random_uncertainty_diversity_and_badge_selection() -> None:
    pool = make_redundant_dataset(n_unique=60, duplicates_per_cluster=3, seed=42)
    pool.seed_initial_labeled_pool(n_initial=12, seed=42, stratified=True)
    _, X_lab, y_lab = pool.get_labeled_data()
    unlabeled = pool.get_unlabeled_data()

    model = SklearnAdapter("logistic_regression", seed=42)
    model.fit(X_lab, y_lab)

    # Deterministic random
    r1 = RandomSampling(seed=7).select(unlabeled, model, batch_size=10)
    r2 = RandomSampling(seed=7).select(unlabeled, model, batch_size=10)
    assert r1.selected_ids == r2.selected_ids
    assert len(set(r1.selected_ids)) == 10

    # Deterministic uncertainty
    e1 = EntropySampling().select(unlabeled, model, batch_size=10)
    e2 = EntropySampling().select(unlabeled, model, batch_size=10)
    assert e1.selected_ids == e2.selected_ids

    lc = LeastConfidenceSampling().select(unlabeled, model, batch_size=10)
    mg = MarginSampling().select(unlabeled, model, batch_size=10)
    cs = CoreSetSampling().select(unlabeled, model, batch_size=10, labeled_features=X_lab)
    div = DiversitySampling(uncertainty_weight=0.5).select(unlabeled, model, batch_size=10, labeled_features=X_lab)
    qbc = QueryByCommittee(n_members=3).select(unlabeled, model, batch_size=10, labeled_features=X_lab, labeled_labels=y_lab)
    bald = BALDSampling(committee_size=3).select(unlabeled, model, batch_size=10, labeled_features=X_lab, labeled_labels=y_lab)
    badge = BADGESampling().select(unlabeled, model, batch_size=10)

    for res in [lc, mg, cs, div, qbc, bald, badge]:
        assert len(res.selected_ids) == 10
        assert len(set(res.selected_ids)) == 10

    # k-means++ helper check
    idx_pp, norms = kmeans_pp_select(np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]], dtype=np.float32), k=2, seed=1)
    assert len(idx_pp) == 2
    assert norms[1] == pytest.approx(10.0)
