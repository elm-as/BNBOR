"""300 DPI static Matplotlib figures for BNBOR cross-sell ranking, transition matrix, and anti-spam."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.core.bnbor_config import PRODUCT_COLUMNS, PRODUCT_LABELS, PlotThemeConfig
from src.core.bnbor_contracts import BnborVisualizationPayload

FIGURE_FILES: tuple[str, ...] = (
    "bnbor_ranking_benchmark.png",
    "bnbor_product_transition_matrix.png",
    "bnbor_antispam_conversion_frontier.png",
)


def _style_axis(ax: plt.Axes, theme: PlotThemeConfig) -> None:
    """Apply clean retail-banking visual styling."""
    ax.set_facecolor(theme.surface_bg)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45, color="#CBD5E1")


def _plot_ranking_benchmark(
    payload: BnborVisualizationPayload,
    theme: PlotThemeConfig,
    out_path: Path,
) -> None:
    """Plot MAP@7, NDCG@7, Recall@3, and HitRate@1 across all 4 recommender tiers."""
    rows = payload.evaluation.ranking_rows
    names = [r.model_name for r in rows]
    y_pos = np.arange(len(names))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), facecolor=theme.page_bg)
    axes[0].barh(y_pos - 0.18, [r.map_at_7 for r in rows], height=0.34, color=theme.navy, label="MAP@7")
    axes[0].barh(y_pos + 0.18, [r.ndcg_at_7 for r in rows], height=0.34, color=theme.teal, label="NDCG@7")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(names, fontsize=9)
    axes[0].set_xlabel("Ranking Score (Higher Is Better)")
    axes[0].set_title("OOT Recommender Benchmark: MAP@7 & NDCG@7", fontweight="bold", color=theme.navy)
    axes[0].legend(frameon=False, fontsize=8.5)
    _style_axis(axes[0], theme)

    axes[1].barh(y_pos - 0.18, [r.recall_at_3 for r in rows], height=0.34, color=theme.amber, label="Recall@3")
    axes[1].barh(y_pos + 0.18, [r.hit_rate_at_1 for r in rows], height=0.34, color=theme.crimson, label="HitRate@1")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(names, fontsize=9)
    axes[1].set_xlabel("Top-K Adoption Capture")
    axes[1].set_title("Top-1 & Top-3 Cross-Sell Hit Rates", fontweight="bold", color=theme.navy)
    axes[1].legend(frameon=False, fontsize=8.5)
    _style_axis(axes[1], theme)

    fig.tight_layout()
    fig.savefig(out_path, dpi=theme.dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_transition_heatmap(
    payload: BnborVisualizationPayload,
    theme: PlotThemeConfig,
    out_path: Path,
) -> None:
    """Plot top-12 most active banking product transition probabilities P(adopt j | holds i)."""
    trans = payload.evaluation.transition_matrix
    acq_totals = payload.dataset.train_panel.new_acquisitions.sum(axis=0)
    top_idx = np.argsort(-acq_totals)[:12]
    sub_mat = trans[np.ix_(top_idx, top_idx)] * 100.0
    labels = [PRODUCT_LABELS[PRODUCT_COLUMNS[i]] for i in top_idx]

    fig, ax = plt.subplots(figsize=(10.5, 8.2), facecolor=theme.page_bg)
    im = ax.imshow(sub_mat, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_title("Banking Product Adoption Transition Matrix P(Adopt j at t | Holds i at t-1) (%)", fontweight="bold", color=theme.navy)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.set_label("Monthly Transition Probability (%)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=theme.dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_antispam_frontier(
    payload: BnborVisualizationPayload,
    theme: PlotThemeConfig,
    out_path: Path,
) -> None:
    """Plot conversion rate lift and net commercial margin under anti-spam contact caps."""
    rows = payload.evaluation.anti_spam_rows
    labels = [r.policy_name.replace(" (", "\n(") for r in rows]
    x_pos = np.arange(len(rows))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), facecolor=theme.page_bg)
    conv_vals = [r.conversion_rate_pct for r in rows]
    axes[0].bar(x_pos, conv_vals, color=[theme.slate, theme.navy, theme.teal, theme.amber], width=0.55)
    for idx, val in enumerate(conv_vals):
        axes[0].text(idx, val + 0.15, f"{val:.2f}%", ha="center", fontsize=8.5, fontweight="bold", color=theme.navy)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylabel("Top-1 Offer Conversion Rate (%)")
    axes[0].set_title("Anti-Spam Precision Lift by Contact Cap", fontweight="bold", color=theme.navy)
    _style_axis(axes[0], theme)

    margin_k = [r.net_margin_eur / 1e3 for r in rows]
    bar_c = [theme.teal if m >= 0 else theme.crimson for m in margin_k]
    axes[1].bar(x_pos, margin_k, color=bar_c, width=0.55)
    axes[1].axhline(0.0, color=theme.navy, linewidth=1.0)
    for idx, val in enumerate(margin_k):
        offset = 0.8 if val >= 0 else -2.0
        axes[1].text(idx, val + offset, f"€{val:+.1f}K", ha="center", fontsize=8.5, fontweight="bold", color=theme.navy)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_ylabel("Net Commercial Margin (€ Thousands)")
    axes[1].set_title("Campaign Net Economics (€45 Margin vs €1.50 Contact Cost)", fontweight="bold", color=theme.navy)
    _style_axis(axes[1], theme)

    fig.tight_layout()
    fig.savefig(out_path, dpi=theme.dpi, bbox_inches="tight")
    plt.close(fig)


def render_bnbor_figures(
    payload: BnborVisualizationPayload,
    theme: PlotThemeConfig,
    images_dir: Path,
) -> tuple[Path, ...]:
    """Render all three 300 DPI static PNG figures for BNBOR."""
    images_dir.mkdir(parents=True, exist_ok=True)
    paths = tuple(images_dir / name for name in FIGURE_FILES)
    _plot_ranking_benchmark(payload, theme, paths[0])
    _plot_transition_heatmap(payload, theme, paths[1])
    _plot_antispam_frontier(payload, theme, paths[2])
    return paths
