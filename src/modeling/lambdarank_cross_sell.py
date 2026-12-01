"""LightGBM LambdaRank Gradient Boosted Cross-Sell Recommender for BNBOR."""

from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np

from src.core.bnbor_config import BnborModelConfig
from src.core.bnbor_contracts import BnborDatasetBundle, MonthlyCohortPanel, RankingModelOutput


def _select_rank_train_indices(panel: MonthlyCohortPanel, cfg: BnborModelConfig) -> np.ndarray:
    """Keep all training adopters plus a deterministic sample of non-adopters for LambdaRank."""
    adopters = np.flatnonzero(panel.new_acquisitions.sum(axis=1) > 0)
    non_adopters = np.flatnonzero(panel.new_acquisitions.sum(axis=1) == 0)
    rng = np.random.default_rng(cfg.seed)
    n_bg = max(0, min(len(non_adopters), cfg.max_train_rank_customers - len(adopters)))
    picked_bg = rng.choice(non_adopters, size=n_bg, replace=False) if n_bg > 0 else np.empty(0, dtype=np.int64)
    return np.sort(np.concatenate([adopters, picked_bg]))


def _build_candidate_matrix(
    panel: MonthlyCohortPanel,
    user_indices: np.ndarray,
    aux_signals: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Expand (customer, 24 candidate products) rows with demographics, Markov, ALS, and prior signals."""
    trans_mat, item_f, priors = aux_signals
    n_users = len(user_indices)
    n_prods = panel.prev_holdings.shape[1]
    demo = panel.demo_features[user_indices]
    prev_h = panel.prev_holdings[user_indices].astype(np.float32)

    markov_raw = prev_h @ trans_mat.astype(np.float32)
    counts = np.maximum(prev_h.sum(axis=1, keepdims=True), 1.0)
    markov_score = markov_raw / counts

    eye_k = 0.25 * np.eye(item_f.shape[1], dtype=np.float64)
    user_f = np.linalg.solve((item_f.T @ item_f + eye_k).T, (prev_h.astype(np.float64) @ item_f).T).T
    als_score = (user_f @ item_f.T).astype(np.float32)

    demo_rep = np.repeat(demo, n_prods, axis=0)
    prod_ids = np.tile(np.arange(n_prods, dtype=np.float32), n_users)[:, None]
    prior_col = np.tile(priors.astype(np.float32), n_users)[:, None]
    already_owned = prev_h.reshape(-1, 1)
    markov_col = markov_score.reshape(-1, 1)
    als_col = als_score.reshape(-1, 1)

    x_mat = np.hstack([demo_rep, prod_ids, prior_col, already_owned, markov_col, als_col])
    y_vec = panel.new_acquisitions[user_indices].reshape(-1).astype(np.int32)
    groups = np.full(n_users, n_prods, dtype=np.int32)
    return x_mat, y_vec, groups


def fit_predict_lambdarank(
    dataset: BnborDatasetBundle,
    aux_signals: tuple[np.ndarray, np.ndarray],
    cfg: BnborModelConfig,
) -> RankingModelOutput:
    """Train LightGBM LambdaRank on (customer, 24-product) groups and score OOT test customers."""
    t0 = time.perf_counter()
    trans_mat, item_f = aux_signals
    priors = dataset.train_panel.new_acquisitions.mean(axis=0).astype(np.float64)
    train_idx = _select_rank_train_indices(dataset.train_panel, cfg)

    x_tr, y_tr, g_tr = _build_candidate_matrix(dataset.train_panel, train_idx, (trans_mat, item_f, priors))
    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        n_estimators=160,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=40,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=cfg.seed,
        verbose=-1,
    )
    ranker.fit(x_tr, y_tr, group=g_tr)

    all_test_idx = np.arange(len(dataset.test_panel.customer_ids))
    x_te, _, _ = _build_candidate_matrix(dataset.test_panel, all_test_idx, (trans_mat, item_f, priors))
    raw_scores = ranker.predict(x_te).reshape(len(all_test_idx), dataset.test_panel.prev_holdings.shape[1])
    scores = raw_scores.astype(np.float64)
    scores[dataset.test_panel.prev_holdings == 1] = -1e9
    return RankingModelOutput(
        model_name="LightGBM LambdaRank (Cross-Sell)",
        test_scores=scores,
        train_seconds=round(time.perf_counter() - t0, 4),
    )
