"""End-to-end CLI orchestrator for BNBOR: Banking Next-Best-Offer & Cross-Sell Ranking."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

from src.core.bnbor_config import BnborPipelineConfig
from src.core.bnbor_contracts import BnborVisualizationPayload
from src.evaluation.ranking_and_antispam_metrics import build_bnbor_evaluation_report
from src.features.adoption_panel_builder import build_bnbor_dataset_bundle
from src.ingestion.santander_loader import (
    ensure_santander_parquet_files,
    load_santander_monthly_snapshots,
)
from src.modeling.collaborative_als_and_markov import (
    fit_predict_implicit_als,
    fit_predict_markov_transition,
    fit_predict_popularity_baseline,
)
from src.modeling.lambdarank_cross_sell import fit_predict_lambdarank
from src.visualization.bnbor_plotly_dashboard import generate_bnbor_dashboard
from src.visualization.bnbor_static_figures import FIGURE_FILES, render_bnbor_figures


def _serialize_results(payload: BnborVisualizationPayload, config: BnborPipelineConfig) -> dict:
    """Serialize BNBOR cohort stats, MAP@7/NDCG@7 benchmark, and anti-spam campaign KPIs."""
    ev = payload.evaluation
    best_row = next(r for r in ev.ranking_rows if r.model_name == ev.best_model_name)
    best_campaign = max(ev.anti_spam_rows, key=lambda r: r.net_margin_eur)
    mass_campaign = ev.anti_spam_rows[0]
    return {
        "project": "BNBOR",
        "dataset": {
            "source": "Santander Product Recommendation (24 Retail Banking Products)",
            "total_raw_rows_scanned": payload.dataset.total_raw_rows_scanned,
            "sampled_customers_train": payload.dataset.sampled_customers_train,
            "sampled_customers_test": payload.dataset.sampled_customers_test,
            "train_adopters": payload.dataset.train_adopters,
            "test_adopters": payload.dataset.test_adopters,
        },
        "primary_kpis": {
            "best_model": ev.best_model_name,
            "best_map_at_7": best_row.map_at_7,
            "best_ndcg_at_7": best_row.ndcg_at_7,
            "best_recall_at_3": best_row.recall_at_3,
            "best_hit_rate_at_1": best_row.hit_rate_at_1,
            "best_antispam_policy": best_campaign.policy_name,
            "best_antispam_conversion_pct": best_campaign.conversion_rate_pct,
            "mass_blast_conversion_pct": mass_campaign.conversion_rate_pct,
            "best_antispam_net_margin_eur": best_campaign.net_margin_eur,
            "mass_blast_net_margin_eur": mass_campaign.net_margin_eur,
            "zero_leakage_verified": ev.zero_leakage_verified,
        },
        "ranking_benchmark": [asdict(r) for r in ev.ranking_rows],
        "anti_spam_simulation": [asdict(r) for r in ev.anti_spam_rows],
        "hyperparameters": asdict(config.model),
        "figures": list(FIGURE_FILES),
    }


def execute_bnbor_pipeline(config: BnborPipelineConfig) -> dict:
    """Run all six BNBOR stages and export JSON, PNG, and HTML artifacts."""
    print("[1/6] Scanning Santander 24-product Parquet snapshots...")
    pq_files = ensure_santander_parquet_files(config.paths)
    snapshots, total_scanned = load_santander_monthly_snapshots(pq_files, config.model)

    print("[2/6] Building chronological (t-1 -> t) product adoption panels...")
    dataset = build_bnbor_dataset_bundle(snapshots, total_scanned, config.model)

    print("[3/6] Fitting Popularity, Markov Transition, Implicit ALS, and LightGBM LambdaRank...")
    pop_out = fit_predict_popularity_baseline(dataset)
    markov_out, trans_mat = fit_predict_markov_transition(dataset)
    als_out, item_f = fit_predict_implicit_als(dataset, config.model)
    rank_out = fit_predict_lambdarank(dataset, (trans_mat, item_f), config.model)
    outputs = (pop_out, markov_out, als_out, rank_out)

    print("[4/6] Evaluating MAP@7, NDCG@7, Recall@3, and Anti-Spam commercial policies...")
    evaluation = build_bnbor_evaluation_report(dataset, (outputs, trans_mat), config.model)

    print("[5/6] Rendering 300 DPI PNGs and interactive Plotly dashboard...")
    payload = BnborVisualizationPayload(dataset=dataset, outputs=outputs, evaluation=evaluation)
    render_bnbor_figures(payload, config.theme, config.paths.images_dir)
    generate_bnbor_dashboard(payload, config.theme, config.paths.dashboard_html_path)

    print("[6/6] Serializing artifacts/results.json...")
    results = _serialize_results(payload, config)
    config.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    config.paths.results_json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    """CLI entrypoint for BNBOR."""
    config = BnborPipelineConfig.create_default(Path(__file__).resolve().parent)
    summary = execute_bnbor_pipeline(config)
    kpis = summary["primary_kpis"]
    print(
        f"Completed BNBOR | Best={kpis['best_model']} | MAP@7={kpis['best_map_at_7']:.4f} "
        f"| NDCG@7={kpis['best_ndcg_at_7']:.4f} | Best Margin=EUR {kpis['best_antispam_net_margin_eur']:,.0f}"
    )


if __name__ == "__main__":
    main()
