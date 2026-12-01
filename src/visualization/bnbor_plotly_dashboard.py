"""Standalone HTML5 Plotly executive dashboard for BNBOR."""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.core.bnbor_config import PlotThemeConfig
from src.core.bnbor_contracts import BnborVisualizationPayload


def generate_bnbor_dashboard(
    payload: BnborVisualizationPayload,
    theme: PlotThemeConfig,
    output_path: Path,
) -> Path:
    """Build self-contained HTML5 Plotly dashboard for cross-sell ranking and anti-spam economics."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rank_rows = payload.evaluation.ranking_rows
    spam_rows = payload.evaluation.anti_spam_rows

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Cross-Sell Ranking Benchmark (MAP@7 & NDCG@7)",
            "Anti-Spam Campaign Net Margin (€)",
        ),
    )
    fig.add_trace(
        go.Bar(name="MAP@7", x=[r.model_name for r in rank_rows], y=[r.map_at_7 for r in rank_rows], marker_color=theme.navy),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(name="NDCG@7", x=[r.model_name for r in rank_rows], y=[r.ndcg_at_7 for r in rank_rows], marker_color=theme.teal),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            name="Net Margin (€)",
            x=[r.policy_name for r in spam_rows],
            y=[r.net_margin_eur for r in spam_rows],
            marker_color=[theme.teal if r.net_margin_eur >= 0 else theme.crimson for r in spam_rows],
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    fig.update_layout(
        title=(
            f"BNBOR Cross-Sell Intelligence | {payload.dataset.sampled_customers_test:,} OOT Customers | "
            f"Best: {payload.evaluation.best_model_name}"
        ),
        barmode="group",
        template="plotly_white",
        paper_bgcolor=theme.page_bg,
        plot_bgcolor=theme.surface_bg,
        font={"family": "Inter, Segoe UI, sans-serif", "color": theme.navy},
        height=520,
    )
    fig.write_html(str(output_path), include_plotlyjs="cdn")
    return output_path
