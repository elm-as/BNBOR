"""Top-K ranking metrics (MAP@7, NDCG@7, Recall@3, HitRate@1) and anti-spam campaign simulation."""

from __future__ import annotations

import numpy as np

from src.core.bnbor_config import BnborModelConfig
from src.core.bnbor_contracts import (
    AntiSpamPolicyRow,
    BnborDatasetBundle,
    BnborEvaluationReport,
    RankingMetricRow,
    RankingModelOutput,
)


def _compute_user_ranking_metrics(
    actual_row: np.ndarray,
    ranked_items: np.ndarray,
    top_k: int,
) -> tuple[float, float, float, float]:
    """Compute (AP@k, NDCG@k, Recall@3, Hit@1) for a single adopting customer."""
    n_rel = int(actual_row.sum())
    if n_rel == 0:
        return 0.0, 0.0, 0.0, 0.0
    hits = actual_row[ranked_items[:top_k]].astype(np.float64)
    ranks = np.arange(1, len(hits) + 1, dtype=np.float64)
    ap_k = float(np.sum((np.cumsum(hits) / ranks) * hits) / min(n_rel, top_k))
    dcg = float(np.sum(hits / np.log2(ranks + 1.0)))
    ideal_hits = np.ones(min(n_rel, top_k), dtype=np.float64)
    idcg = float(np.sum(ideal_hits / np.log2(np.arange(1, len(ideal_hits) + 1) + 1.0)))
    ndcg_k = dcg / max(idcg, 1e-9)
    recall_3 = float(actual_row[ranked_items[:3]].sum() / n_rel)
    hit_1 = float(actual_row[ranked_items[0]])
    return ap_k, ndcg_k, recall_3, hit_1


def evaluate_ranking_outputs(
    new_acquisitions: np.ndarray,
    outputs: tuple[RankingModelOutput, ...],
    top_k: int = 7,
) -> tuple[RankingMetricRow, ...]:
    """Evaluate MAP@7, NDCG@7, Recall@3, and HitRate@1 across all OOT adopting customers."""
    adopter_idx = np.flatnonzero(new_acquisitions.sum(axis=1) > 0)
    rows: list[RankingMetricRow] = []
    for out in outputs:
        if len(adopter_idx) == 0:
            rows.append(RankingMetricRow(out.model_name, 0.0, 0.0, 0.0, 0.0, out.train_seconds))
            continue
        ap_list, ndcg_list, rec3_list, hit1_list = [], [], [], []
        for u_idx in adopter_idx.tolist():
            ranked = np.argsort(-out.test_scores[u_idx], kind="mergesort")
            ap, ndcg, r3, h1 = _compute_user_ranking_metrics(new_acquisitions[u_idx], ranked, top_k)
            ap_list.append(ap)
            ndcg_list.append(ndcg)
            rec3_list.append(r3)
            hit1_list.append(h1)
        rows.append(
            RankingMetricRow(
                model_name=out.model_name,
                map_at_7=round(float(np.mean(ap_list)), 4),
                ndcg_at_7=round(float(np.mean(ndcg_list)), 4),
                recall_at_3=round(float(np.mean(rec3_list)), 4),
                hit_rate_at_1=round(float(np.mean(hit1_list)), 4),
                train_seconds=out.train_seconds,
            )
        )
    return tuple(rows)


def simulate_anti_spam_campaigns(
    dataset: BnborDatasetBundle,
    best_output: RankingModelOutput,
    cfg: BnborModelConfig,
) -> tuple[AntiSpamPolicyRow, ...]:
    """Simulate monthly commercial conversion and net margin under anti-spam contact caps."""
    n_customers = len(dataset.test_panel.customer_ids)
    acq = dataset.test_panel.new_acquisitions
    top1_prod = np.argmax(best_output.test_scores, axis=1)
    top1_score = np.max(best_output.test_scores, axis=1)
    top1_hit = acq[np.arange(n_customers), top1_prod]

    policies = (
        ("Mass Blast (100% Contact, Top-1)", 1.00),
        ("Selective Cross-Sell (Top 40% Cap)", 0.40),
        ("Anti-Spam High-Intent (Top 20% Cap)", 0.20),
        ("VIP Precision Offer (Top 10% Cap)", 0.10),
    )
    order = np.argsort(-top1_score, kind="mergesort")
    rows: list[AntiSpamPolicyRow] = []
    for name, rate in policies:
        n_contact = max(1, int(round(rate * n_customers)))
        chosen = order[:n_contact]
        convs = int(top1_hit[chosen].sum())
        conv_rate = 100.0 * convs / n_contact
        margin = convs * cfg.conversion_margin_eur - n_contact * cfg.contact_cost_eur
        rows.append(
            AntiSpamPolicyRow(
                policy_name=name,
                contact_rate_pct=round(rate * 100.0, 1),
                offers_sent=n_contact,
                conversion_rate_pct=round(conv_rate, 2),
                conversions=convs,
                net_margin_eur=round(margin, 2),
            )
        )
    return tuple(rows)


def build_bnbor_evaluation_report(
    dataset: BnborDatasetBundle,
    model_artifacts: tuple[tuple[RankingModelOutput, ...], np.ndarray],
    cfg: BnborModelConfig,
) -> BnborEvaluationReport:
    """Compile complete MAP@7/NDCG@7 benchmark and anti-spam commercial simulation."""
    outputs, transition_matrix = model_artifacts
    rank_rows = evaluate_ranking_outputs(dataset.test_panel.new_acquisitions, outputs, cfg.top_k)
    best_row = max(rank_rows, key=lambda r: (r.map_at_7, r.ndcg_at_7))
    best_out = next(o for o in outputs if o.model_name == best_row.model_name)
    anti_spam = simulate_anti_spam_campaigns(dataset, best_out, cfg)
    zero_leak = bool(
        np.all(best_out.test_scores[dataset.test_panel.prev_holdings == 1] <= -1e8)
    )
    return BnborEvaluationReport(
        ranking_rows=rank_rows,
        transition_matrix=transition_matrix,
        anti_spam_rows=anti_spam,
        best_model_name=best_row.model_name,
        zero_leakage_verified=zero_leak,
    )
