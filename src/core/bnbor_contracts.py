"""Immutable domain contracts and custom exception for BNBOR."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class BnborDataError(ValueError):
    """Raised when Santander Parquet inputs or required product columns are invalid."""


@dataclass(frozen=True)
class MonthlyCohortPanel:
    """Aligned (t-1 -> t) customer features, prior holdings, and new acquisitions."""

    customer_ids: np.ndarray
    demo_features: np.ndarray
    prev_holdings: np.ndarray
    new_acquisitions: np.ndarray
    feature_names: tuple[str, ...]


@dataclass(frozen=True)
class BnborDatasetBundle:
    """Chronologically separated train and OOT test monthly adoption cohorts."""

    train_panel: MonthlyCohortPanel
    test_panel: MonthlyCohortPanel
    total_raw_rows_scanned: int
    sampled_customers_train: int
    sampled_customers_test: int
    train_adopters: int
    test_adopters: int


@dataclass(frozen=True)
class RankingModelOutput:
    """Predicted 24-product affinity score matrix on OOT test customers."""

    model_name: str
    test_scores: np.ndarray
    train_seconds: float


@dataclass(frozen=True)
class RankingMetricRow:
    """Top-K ranking quality metrics evaluated on OOT product adopters."""

    model_name: str
    map_at_7: float
    ndcg_at_7: float
    recall_at_3: float
    hit_rate_at_1: float
    train_seconds: float


@dataclass(frozen=True)
class AntiSpamPolicyRow:
    """Commercial simulation under monthly contact caps and probability thresholds."""

    policy_name: str
    contact_rate_pct: float
    offers_sent: int
    conversion_rate_pct: float
    conversions: int
    net_margin_eur: float


@dataclass(frozen=True)
class BnborEvaluationReport:
    """Aggregated ranking benchmark, transition matrix, and anti-spam campaign results."""

    ranking_rows: tuple[RankingMetricRow, ...]
    transition_matrix: np.ndarray
    anti_spam_rows: tuple[AntiSpamPolicyRow, ...]
    best_model_name: str
    zero_leakage_verified: bool


@dataclass(frozen=True)
class BnborVisualizationPayload:
    """Read-only bundle for static PNG figures and Plotly dashboard."""

    dataset: BnborDatasetBundle
    outputs: tuple[RankingModelOutput, ...]
    evaluation: BnborEvaluationReport
