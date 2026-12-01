"""Santander 24-product Parquet ingestion with unbiased customer-hash sampling."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from src.core.bnbor_config import (
    KAGGLE_DATASET_SLUG,
    KAGGLE_EXECUTABLE,
    PRODUCT_COLUMNS,
    BnborModelConfig,
    BnborPathConfig,
)
from src.core.bnbor_contracts import BnborDataError

USE_COLUMNS: tuple[str, ...] = (
    "fecha_dato",
    "ncodpers",
    "sexo",
    "age",
    "antiguedad",
    "ind_nuevo",
    "ind_actividad_cliente",
    "renta",
    "segmento",
) + PRODUCT_COLUMNS


def ensure_santander_parquet_files(paths: BnborPathConfig) -> tuple[Path, ...]:
    """Ensure Santander Parquet partitions exist locally, downloading via Kaggle if absent."""
    paths.raw_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(paths.raw_dir.rglob("*.parquet"))
    if existing:
        return tuple(existing)

    env = os.environ.copy()
    if paths.kaggle_config_dir.exists():
        env["KAGGLE_CONFIG_DIR"] = str(paths.kaggle_config_dir)
    cmd = [
        KAGGLE_EXECUTABLE,
        "datasets",
        "download",
        "-d",
        KAGGLE_DATASET_SLUG,
        "-p",
        str(paths.raw_dir),
        "--unzip",
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise BnborDataError(f"Kaggle download failed for Santander Parquet: {proc.stderr.strip()}")
    found = sorted(paths.raw_dir.rglob("*.parquet"))
    if not found:
        raise BnborDataError(f"No Parquet files found in {paths.raw_dir} after extraction.")
    return tuple(found)


def load_santander_monthly_snapshots(
    parquet_files: tuple[Path, ...],
    model_cfg: BnborModelConfig,
) -> tuple[pd.DataFrame, int]:
    """Load the required three monthly snapshots with deterministic unbiased customer hashing.

    Inputs:
        parquet_files: Sorted tuple of Santander Parquet file paths.
        model_cfg: Frozen ``BnborModelConfig``.

    Returns:
        Tuple of ``(snapshots_df, total_raw_rows_scanned)``.
    """
    target_dates = {
        model_cfg.train_prev_date,
        model_cfg.train_target_date,
        model_cfg.test_prev_date,
        model_cfg.test_target_date,
    }
    frames: list[pd.DataFrame] = []
    scanned = 0
    for pq_path in parquet_files:
        date_col = pd.read_parquet(pq_path, columns=["fecha_dato"])
        scanned += int(len(date_col))
        if not set(date_col["fecha_dato"].unique()).intersection(target_dates):
            continue
        chunk = pd.read_parquet(pq_path, columns=list(USE_COLUMNS))
        chunk = chunk[chunk["fecha_dato"].isin(target_dates)]
        # Unbiased deterministic hash on customer ID preserves true adoption prevalence.
        chunk = chunk[(chunk["ncodpers"] % model_cfg.customer_hash_mod) == 0]
        if not chunk.empty:
            frames.append(chunk)

    if not frames:
        raise BnborDataError(f"No Santander records found for dates {sorted(target_dates)}.")
    combined = pd.concat(frames, ignore_index=True)
    for col in PRODUCT_COLUMNS:
        combined[col] = pd.to_numeric(combined[col], errors="coerce").fillna(0).astype(np.int8)
    return combined, scanned
