"""Chronological (t-1 -> t) product adoption panel builder with zero look-ahead leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.bnbor_config import PRODUCT_COLUMNS, BnborModelConfig
from src.core.bnbor_contracts import BnborDataError, BnborDatasetBundle, MonthlyCohortPanel

DEMO_FEATURE_NAMES: tuple[str, ...] = (
    "age",
    "antiguedad",
    "ind_nuevo",
    "ind_actividad_cliente",
    "log_renta",
    "is_female",
    "seg_top",
    "seg_particulares",
    "seg_universitario",
    "prev_product_count",
)


def _encode_customer_demographics(prev_df: pd.DataFrame, prev_holdings: np.ndarray) -> np.ndarray:
    """Encode strictly t-1 customer demographics and current product count."""
    age = pd.to_numeric(prev_df["age"], errors="coerce").clip(18, 100).fillna(40.0).to_numpy(np.float32)
    antig = pd.to_numeric(prev_df["antiguedad"], errors="coerce").clip(0, 300).fillna(24.0).to_numpy(np.float32)
    nuevo = pd.to_numeric(prev_df["ind_nuevo"], errors="coerce").fillna(0.0).to_numpy(np.float32)
    active = pd.to_numeric(prev_df["ind_actividad_cliente"], errors="coerce").fillna(0.0).to_numpy(np.float32)
    renta = pd.to_numeric(prev_df["renta"], errors="coerce").clip(lower=0.0).fillna(100000.0).to_numpy(np.float32)
    is_female = (prev_df["sexo"].astype(str).str.upper() == "H").astype(np.float32).to_numpy()
    seg = prev_df["segmento"].astype(str)
    seg_top = seg.str.contains("01", na=False).astype(np.float32).to_numpy()
    seg_part = seg.str.contains("02", na=False).astype(np.float32).to_numpy()
    seg_univ = seg.str.contains("03", na=False).astype(np.float32).to_numpy()
    prod_cnt = prev_holdings.sum(axis=1).astype(np.float32)
    return np.column_stack(
        [age, antig, nuevo, active, np.log1p(renta), is_female, seg_top, seg_part, seg_univ, prod_cnt]
    )


def _align_monthly_pair(
    snapshots: pd.DataFrame,
    prev_date: str,
    target_date: str,
) -> MonthlyCohortPanel:
    """Join customer records at t-1 and t to compute strictly new acquisitions at t."""
    df_prev = snapshots[snapshots["fecha_dato"] == prev_date].drop_duplicates("ncodpers")
    df_curr = snapshots[snapshots["fecha_dato"] == target_date].drop_duplicates("ncodpers")
    common_ids = np.intersect1d(df_prev["ncodpers"].to_numpy(), df_curr["ncodpers"].to_numpy())
    if len(common_ids) == 0:
        raise BnborDataError(f"Zero overlapping customers between {prev_date} and {target_date}.")

    prev_aligned = df_prev.set_index("ncodpers").loc[common_ids].reset_index()
    curr_aligned = df_curr.set_index("ncodpers").loc[common_ids].reset_index()

    prev_h = prev_aligned[list(PRODUCT_COLUMNS)].to_numpy(dtype=np.int8)
    curr_h = curr_aligned[list(PRODUCT_COLUMNS)].to_numpy(dtype=np.int8)
    # Only newly adopted products (0 at t-1 -> 1 at t) are valid cross-sell targets.
    new_acq = ((curr_h == 1) & (prev_h == 0)).astype(np.int8)
    demo_x = _encode_customer_demographics(prev_aligned, prev_h)
    return MonthlyCohortPanel(
        customer_ids=common_ids.astype(np.int64),
        demo_features=demo_x,
        prev_holdings=prev_h,
        new_acquisitions=new_acq,
        feature_names=DEMO_FEATURE_NAMES,
    )


def build_bnbor_dataset_bundle(
    snapshots: pd.DataFrame,
    total_scanned: int,
    model_cfg: BnborModelConfig,
) -> BnborDatasetBundle:
    """Construct chronologically separated train and OOT test Santander adoption panels."""
    train_panel = _align_monthly_pair(snapshots, model_cfg.train_prev_date, model_cfg.train_target_date)
    test_panel = _align_monthly_pair(snapshots, model_cfg.test_prev_date, model_cfg.test_target_date)
    return BnborDatasetBundle(
        train_panel=train_panel,
        test_panel=test_panel,
        total_raw_rows_scanned=total_scanned,
        sampled_customers_train=int(len(train_panel.customer_ids)),
        sampled_customers_test=int(len(test_panel.customer_ids)),
        train_adopters=int((train_panel.new_acquisitions.sum(axis=1) > 0).sum()),
        test_adopters=int((test_panel.new_acquisitions.sum(axis=1) > 0).sum()),
    )
