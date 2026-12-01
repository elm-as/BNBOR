"""Popularity, Markov product-transition, and Implicit ALS Collaborative Filtering models."""

from __future__ import annotations

import time

import numpy as np

from src.core.bnbor_config import BnborModelConfig
from src.core.bnbor_contracts import BnborDatasetBundle, RankingModelOutput


def compute_product_transition_matrix(
    prev_holdings: np.ndarray,
    new_acquisitions: np.ndarray,
) -> np.ndarray:
    """Compute conditional transition matrix P(adopt j at t | holds i at t-1) with Laplace smoothing."""
    n_products = prev_holdings.shape[1]
    prev_f = prev_holdings.astype(np.float64)
    acq_f = new_acquisitions.astype(np.float64)
    co_adopt = prev_f.T @ acq_f
    denom = np.maximum(prev_f.sum(axis=0)[:, None], 1.0) + 10.0
    trans = (co_adopt + 0.05) / denom
    np.fill_diagonal(trans, 0.0)
    return trans.astype(np.float64)


def fit_predict_popularity_baseline(dataset: BnborDatasetBundle) -> RankingModelOutput:
    """Score unowned products strictly by global training-month adoption frequency."""
    t0 = time.perf_counter()
    priors = dataset.train_panel.new_acquisitions.mean(axis=0).astype(np.float64)
    n_test = len(dataset.test_panel.customer_ids)
    scores = np.tile(priors[None, :], (n_test, 1))
    scores[dataset.test_panel.prev_holdings == 1] = -1e9
    return RankingModelOutput(
        model_name="Popularity Prior Baseline",
        test_scores=scores,
        train_seconds=round(time.perf_counter() - t0, 4),
    )


def fit_predict_markov_transition(dataset: BnborDatasetBundle) -> tuple[RankingModelOutput, np.ndarray]:
    """Predict next-best-offer scores via empirical Markov holding-to-adoption transitions."""
    t0 = time.perf_counter()
    trans = compute_product_transition_matrix(
        dataset.train_panel.prev_holdings, dataset.train_panel.new_acquisitions
    )
    priors = dataset.train_panel.new_acquisitions.mean(axis=0).astype(np.float64)
    raw = dataset.test_panel.prev_holdings.astype(np.float64) @ trans
    counts = np.maximum(dataset.test_panel.prev_holdings.sum(axis=1, keepdims=True), 1.0)
    scores = 0.75 * (raw / counts) + 0.25 * priors[None, :]
    scores[dataset.test_panel.prev_holdings == 1] = -1e9
    return (
        RankingModelOutput(
            model_name="Markov Transition Matrix",
            test_scores=scores,
            train_seconds=round(time.perf_counter() - t0, 4),
        ),
        trans,
    )


def _solve_als_factors(
    interaction: np.ndarray,
    cfg: BnborModelConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Run deterministic implicit-feedback Alternating Least Squares (Hu-Koren-Volinsky)."""
    rng = np.random.default_rng(cfg.seed)
    n_users, n_items = interaction.shape
    k = cfg.als_factors
    item_f = rng.normal(0.0, 0.1, size=(n_items, k)).astype(np.float64)
    eye_k = cfg.als_reg * np.eye(k, dtype=np.float64)
    user_f = np.zeros((n_users, k), dtype=np.float64)

    # Fold user/item updates in vectorized closed form for fast, deterministic convergence.
    conf = 1.0 + cfg.als_alpha * interaction
    for _ in range(cfg.als_iterations):
        yt_y = item_f.T @ item_f + eye_k
        rhs_u = (conf * interaction) @ item_f
        user_f = np.linalg.solve(yt_y.T, rhs_u.T).T

        xt_x = user_f.T @ user_f + eye_k
        rhs_i = (conf * interaction).T @ user_f
        item_f = np.linalg.solve(xt_x.T, rhs_i.T).T
    return user_f, item_f


def fit_predict_implicit_als(
    dataset: BnborDatasetBundle,
    cfg: BnborModelConfig,
) -> tuple[RankingModelOutput, np.ndarray]:
    """Fit Implicit ALS Collaborative Filtering on train holdings+adoptions and project test users."""
    t0 = time.perf_counter()
    # Combine prior holdings (weight 0.5) and newly adopted products (weight 1.0) on train month.
    train_mat = (
        0.5 * dataset.train_panel.prev_holdings.astype(np.float64)
        + 1.0 * dataset.train_panel.new_acquisitions.astype(np.float64)
    )
    _, item_f = _solve_als_factors(train_mat, cfg)
    eye_k = cfg.als_reg * np.eye(cfg.als_factors, dtype=np.float64)
    yt_y = item_f.T @ item_f + eye_k

    # Fold-in test users strictly from their t-1 holdings (zero test target leakage).
    test_prev = dataset.test_panel.prev_holdings.astype(np.float64)
    test_user_f = np.linalg.solve(yt_y.T, ((1.0 + cfg.als_alpha * test_prev) * test_prev @ item_f).T).T
    raw_scores = test_user_f @ item_f.T
    scores = raw_scores.copy()
    scores[dataset.test_panel.prev_holdings == 1] = -1e9
    return (
        RankingModelOutput(
            model_name="Implicit ALS Collaborative Filtering",
            test_scores=scores,
            train_seconds=round(time.perf_counter() - t0, 4),
        ),
        item_f,
    )
