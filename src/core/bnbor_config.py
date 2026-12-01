"""Frozen configuration dataclasses and 24 Santander banking product definitions for BNBOR."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

KAGGLE_DATASET_SLUG = "padmanabhanporaiyar/santander-product-recommendation-parquet-data"
KAGGLE_EXECUTABLE = r"C:\Users\elmas\AppData\Local\Programs\Python\Python310\Scripts\kaggle.exe"

PRODUCT_COLUMNS: tuple[str, ...] = (
    "ind_ahor_fin_ult1",
    "ind_aval_fin_ult1",
    "ind_cco_fin_ult1",
    "ind_cder_fin_ult1",
    "ind_cno_fin_ult1",
    "ind_ctju_fin_ult1",
    "ind_ctma_fin_ult1",
    "ind_ctop_fin_ult1",
    "ind_ctpp_fin_ult1",
    "ind_deco_fin_ult1",
    "ind_deme_fin_ult1",
    "ind_dela_fin_ult1",
    "ind_ecue_fin_ult1",
    "ind_fond_fin_ult1",
    "ind_hip_fin_ult1",
    "ind_plan_fin_ult1",
    "ind_pres_fin_ult1",
    "ind_reca_fin_ult1",
    "ind_tjcr_fin_ult1",
    "ind_valo_fin_ult1",
    "ind_viv_fin_ult1",
    "ind_nomina_ult1",
    "ind_nom_pens_ult1",
    "ind_recibo_ult1",
)

PRODUCT_LABELS: dict[str, str] = {
    "ind_ahor_fin_ult1": "Savings Account",
    "ind_aval_fin_ult1": "Guarantees",
    "ind_cco_fin_ult1": "Current Account",
    "ind_cder_fin_ult1": "Derivada Account",
    "ind_cno_fin_ult1": "Payroll Account",
    "ind_ctju_fin_ult1": "Junior Account",
    "ind_ctma_fin_ult1": "Mas Particular Acct",
    "ind_ctop_fin_ult1": "Particular Account",
    "ind_ctpp_fin_ult1": "Particular Plus Acct",
    "ind_deco_fin_ult1": "Short-Term Deposit",
    "ind_deme_fin_ult1": "Medium-Term Deposit",
    "ind_dela_fin_ult1": "Long-Term Deposit",
    "ind_ecue_fin_ult1": "E-Account",
    "ind_fond_fin_ult1": "Investment Funds",
    "ind_hip_fin_ult1": "Mortgage",
    "ind_plan_fin_ult1": "Pension Plan",
    "ind_pres_fin_ult1": "Personal Loan",
    "ind_reca_fin_ult1": "Taxes",
    "ind_tjcr_fin_ult1": "Credit Card",
    "ind_valo_fin_ult1": "Securities",
    "ind_viv_fin_ult1": "Home Account",
    "ind_nomina_ult1": "Payroll Direct Dep",
    "ind_nom_pens_ult1": "Pension Direct Dep",
    "ind_recibo_ult1": "Direct Debit",
}


@dataclass(frozen=True)
class BnborPathConfig:
    """Filesystem paths for Santander Parquet data, artifacts, and figures."""

    project_root: Path
    raw_dir: Path
    artifacts_dir: Path
    images_dir: Path
    results_json_path: Path
    dashboard_html_path: Path
    kaggle_config_dir: Path


@dataclass(frozen=True)
class BnborModelConfig:
    """Hyperparameters for ALS Collaborative Filtering, LambdaRank, and Anti-Spam policy."""

    train_prev_date: str = "2016-03-28"
    train_target_date: str = "2016-04-28"
    test_prev_date: str = "2016-04-28"
    test_target_date: str = "2016-05-28"
    customer_hash_mod: int = 8
    als_factors: int = 12
    als_iterations: int = 10
    als_reg: float = 0.25
    als_alpha: float = 15.0
    max_train_rank_customers: int = 6000
    top_k: int = 7
    contact_cost_eur: float = 1.50
    conversion_margin_eur: float = 45.0
    seed: int = 42


@dataclass(frozen=True)
class PlotThemeConfig:
    """Institutional retail-banking visual palette."""

    page_bg: str = "#F7F8FA"
    surface_bg: str = "#FFFFFF"
    navy: str = "#0F2942"
    teal: str = "#0F766E"
    amber: str = "#B45309"
    crimson: str = "#B91C1C"
    slate: str = "#475569"
    dpi: int = 300


@dataclass(frozen=True)
class BnborPipelineConfig:
    """Master immutable configuration for BNBOR."""

    paths: BnborPathConfig
    model: BnborModelConfig
    theme: PlotThemeConfig

    @classmethod
    def create_default(cls, root_dir: Path) -> BnborPipelineConfig:
        """Build default frozen configuration anchored at project root."""
        root = root_dir.resolve()
        kaggle_env = os.environ.get("KAGGLE_CONFIG_DIR")
        kaggle_dir = Path(kaggle_env) if kaggle_env else root.parent / "PCCF"
        paths = BnborPathConfig(
            project_root=root,
            raw_dir=root / "data" / "raw",
            artifacts_dir=root / "artifacts",
            images_dir=root / "images",
            results_json_path=root / "artifacts" / "results.json",
            dashboard_html_path=root / "artifacts" / "dashboard.html",
            kaggle_config_dir=kaggle_dir,
        )
        return cls(paths=paths, model=BnborModelConfig(), theme=PlotThemeConfig())
