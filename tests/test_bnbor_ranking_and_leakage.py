"""Unit tests for BNBOR cross-sell ranking, already-owned masking, MAP@7, and anti-spam."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.core.bnbor_config import PRODUCT_COLUMNS, BnborModelConfig
from src.core.bnbor_contracts import BnborDataError
from src.evaluation.ranking_and_antispam_metrics import build_bnbor_evaluation_report
from src.features.adoption_panel_builder import build_bnbor_dataset_bundle
from src.modeling.collaborative_als_and_markov import (
    fit_predict_implicit_als,
    fit_predict_markov_transition,
    fit_predict_popularity_baseline,
)
from src.modeling.lambdarank_cross_sell import fit_predict_lambdarank


def _build_synthetic_santander_snapshots(n_users: int = 180) -> pd.DataFrame:
    """Generate a 3-month synthetic 24-product retail banking panel."""
    rng = np.random.default_rng(7)
    rows = []
    dates = ["2016-03-28", "2016-04-28", "2016-05-28"]
    base_h = (rng.random((n_users, 24)) < 0.12).astype(np.int8)
    for m_idx, dt in enumerate(dates):
        curr_h = base_h.copy()
        if m_idx >= 1:
            add_mask = (rng.random((n_users, 24)) < 0.03) & (curr_h == 0)
            # Make product 2 (Current Account) and 23 (Direct Debit) strongly correlated
            add_mask[:, 23] = (curr_h[:, 2] == 1) & (curr_h[:, 23] == 0) & (rng.random(n_users) < 0.45)
            curr_h = np.clip(curr_h + add_mask.astype(np.int8), 0, 1)
            base_h = curr_h
        for u in range(n_users):
            rec = {
                "fecha_dato": dt,
                "ncodpers": 1000 + u,
                "sexo": "H" if u % 2 == 0 else "V",
                "age": 25 + (u % 50),
                "antiguedad": 12 + (u % 80),
                "ind_nuevo": 0,
                "ind_actividad_cliente": 1 if u % 3 != 0 else 0,
                "renta": 60000.0 + u * 400.0,
                "segmento": "02 - PARTICULARES",
            }
            for p_i, col in enumerate(PRODUCT_COLUMNS):
                rec[col] = int(curr_h[u, p_i])
            rows.append(rec)
    return pd.DataFrame(rows)


def test_missing_dates_raises_bnbor_data_error() -> None:
    """Missing target snapshot dates must raise BnborDataError explicitly."""
    df = _build_synthetic_santander_snapshots(30)
    df = df[df["fecha_dato"] == "2016-03-28"]
    with pytest.raises(BnborDataError):
        build_bnbor_dataset_bundle(df, total_scanned=30, model_cfg=BnborModelConfig())


def test_end_to_end_ranking_and_zero_already_owned_leakage() -> None:
    """All 4 recommenders must mask already-owned products and return valid MAP@7/NDCG@7."""
    df = _build_synthetic_santander_snapshots(160)
    cfg = BnborModelConfig(als_factors=6, als_iterations=5, max_train_rank_customers=160)
    bundle = build_bnbor_dataset_bundle(df, total_scanned=len(df), model_cfg=cfg)

    pop = fit_predict_popularity_baseline(bundle)
    markov, trans = fit_predict_markov_transition(bundle)
    als, item_f = fit_predict_implicit_als(bundle, cfg)
    rank = fit_predict_lambdarank(bundle, (trans, item_f), cfg)
    outputs = (pop, markov, als, rank)

    for out in outputs:
        owned_mask = bundle.test_panel.prev_holdings == 1
        assert np.all(out.test_scores[owned_mask] <= -1e8), f"{out.model_name} leaked already-owned item!"

    report = build_bnbor_evaluation_report(bundle, (outputs, trans), cfg)
    assert report.zero_leakage_verified
    assert len(report.ranking_rows) == 4
    assert all(0.0 <= r.map_at_7 <= 1.0 and 0.0 <= r.ndcg_at_7 <= 1.0 for r in report.ranking_rows)
    assert len(report.anti_spam_rows) == 4
