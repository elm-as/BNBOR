<div align="center">

# BNBOR - Banking Next-Best-Offer & Cross-Sell Ranking
### Multi-Product Learning-to-Rank (`LambdaRank`), Markov Transitions, Implicit ALS & Anti-Spam Economics

<br/>

![Kaggle](https://img.shields.io/badge/Dataset-Santander%2024%20Products-0F2942?style=flat-square&logo=kaggle&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![LambdaRank](https://img.shields.io/badge/MAP%407-0.8309%20(LambdaRank)-0F766E?style=flat-square)
![NDCG](https://img.shields.io/badge/NDCG%407-0.8731%20%7C%20Recall%403%2091.3%25-0F766E?style=flat-square)
![AntiSpam](https://img.shields.io/badge/Anti--Spam%20Swing-%2B%E2%82%AC66.2K%20Margin-B45309?style=flat-square)
![Charter](https://img.shields.io/badge/Charter-ELMAS.md%20Compliant-0F766E?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)

**A retail banking cross-sell ranking engine trained on 13.6M real monthly Santander product holdings to recommend the next unowned banking product while preventing commercial spam.**

</div>

<br/>

<table align="center">
<tr>
<td align="center"><h2>13,647,309</h2><sub>raw Santander rows scanned</sub></td>
<td align="center"><h2>115,806</h2><sub>unbiased OOT customers (May 2016)</sub></td>
<td align="center"><h2>0.8309</h2><sub>LambdaRank OOT MAP@7</sub></td>
<td align="center"><h2>0.8731</h2><sub>LambdaRank OOT NDCG@7</sub></td>
<td align="center"><h2>72.15%</h2><sub>Top-1 adoption Hit Rate</sub></td>
<td align="center"><h2>+€66,202</h2><sub>Anti-Spam margin swing vs blast</sub></td>
</tr>
</table>

---

## Table of Contents

1. [Retail Banking Cross-Sell Problem & Leakage Guards](#retail-banking-cross-sell-problem--leakage-guards)
2. [System Architecture](#system-architecture)
3. [Variable Dictionary & Hyperparameters](#variable-dictionary--hyperparameters)
4. [Out-of-Time Ranking Benchmark (MAP@7 & NDCG@7)](#out-of-time-ranking-benchmark-map7--ndcg7)
5. [Anti-Spam Commercial Simulation](#anti-spam-commercial-simulation)
6. [Visual Evidence & Interactive Dashboard](#visual-evidence--interactive-dashboard)
7. [Quickstart & Reproduction](#quickstart--reproduction)
8. [Scientific Conclusion](#scientific-conclusion)

---

## Retail Banking Cross-Sell Problem & Leakage Guards

Every month, a retail bank must decide which of **24 banking products** (current accounts, savings, payroll, credit cards, mortgages, pensions, funds, direct debits) to propose next to each customer:
- **Zero Already-Owned Leakage**: Only genuinely new product acquisitions ($h_{u,p,t}=1 \land h_{u,p,t-1}=0$) count as positive targets; every already-owned product is masked at `-1e9` across all 4 models.
- **Chronological Out-of-Time Evaluation**: Trained strictly on `2016-03-28 → 2016-04-28` (`115,388` customers, `3,372` adopters) and evaluated out-of-time on `2016-04-28 → 2016-05-28` (`115,806` customers, `3,505` adopters) using unbiased deterministic customer hashing (`ncodpers % 8 == 0`).

---

## System Architecture

```mermaid
flowchart LR
    A["Santander 35 Parquet Files (13.6M Rows)"] --> B["Unbiased Hash Sampler & Monthly Alignment"]
    B --> C["Strict (t-1 -> t) New-Acquisition Panel"]
    C --> D["Popularity, Markov Transition & Implicit ALS"]
    D --> E["LightGBM LambdaRank (Customer x 24 Products)"]
    E --> F["MAP@7, NDCG@7, Recall@3 & Anti-Spam Policy"]
    F --> G["300 DPI PNGs & Plotly Dashboard"]

    style A fill:#F1F5F9,stroke:#0F2942,color:#0F172A
    style C fill:#CCFBF1,stroke:#0F766E,color:#0F172A
    style E fill:#FEF3C7,stroke:#B45309,color:#0F172A
    style G fill:#E0F2FE,stroke:#0F2942,color:#0F172A
```

---

## Variable Dictionary & Hyperparameters

| Feature Group | Variables | Role |
|---|---|---|
| **Customer Profile (`t-1`)** | `age`, `antiguedad`, `ind_nuevo`, `ind_actividad_cliente`, `log_renta`, `is_female`, `seg_*` | Demographics, tenure, activity status, and banking segment |
| **Equipment State (`t-1`)** | `prev_product_count`, `already_owned` | Portfolio depth and candidate eligibility mask |
| **Sequential & Latent Signals** | `markov_score`, `als_score`, `train_prior`, `product_id` | Conditional transition affinity $P(j \mid i)$ and implicit ALS latent dot-product |

| Hyperparameter | Value | Purpose |
|---|---|---|
| `train_prev_date` → `train_target_date` | `2016-03-28` → `2016-04-28` | Chronological training acquisition pair |
| `test_prev_date` → `test_target_date` | `2016-04-28` → `2016-05-28` | Strict out-of-time evaluation pair |
| `als_factors` / `als_iterations` / `als_alpha` | `12` / `10` / `15.0` | Implicit-feedback ALS latent factorization |
| `LGBMRanker objective` / `n_estimators` | `lambdarank` / `160` | Listwise NDCG optimization grouped by customer |
| `contact_cost_eur` / `conversion_margin_eur` | `€1.50` / `€45.00` | Anti-spam commercial unit economics |

---

## Out-of-Time Ranking Benchmark (MAP@7 & NDCG@7)

| Recommender Tier | OOT MAP@7 | OOT NDCG@7 | Recall@3 | HitRate@1 | Train Time (s) |
|---|---:|---:|---:|---:|---:|
| **Popularity Prior Baseline** | 0.6435 | 0.7320 | 69.42% | 52.72% | 0.03 |
| **Markov Transition Matrix** | 0.7054 | 0.7745 | 74.15% | 57.97% | 0.16 |
| **Implicit ALS Collaborative Filtering** | 0.1186 | 0.1777 | 14.58% | 10.13% | 1.14 |
| **LightGBM LambdaRank (Cross-Sell)** | **0.8309** | **0.8731** | **91.28%** | **72.15%** | 12.03 |

---

## Anti-Spam Commercial Simulation

| Commercial Policy (Top-1 Offer) | Contact Rate | Offers Sent | Conversion Rate | Conversions | Net Margin (€) |
|---|---:|---:|---:|---:|---:|
| **Mass Blast (100% Contact)** | 100.0% | 115,806 | 2.18% | 2,529 | `-€59,904.00` |
| **Selective Cross-Sell (Top 40%)** | 40.0% | 46,322 | 2.62% | 1,215 | `-€14,808.00` |
| **Anti-Spam High-Intent (Top 20%)** | 20.0% | 23,161 | 3.41% | 789 | `+€763.50` |
| **VIP Precision Offer (Top 10%)** | **10.0%** | **11,581** | **4.54%** | **526** | **`+€6,298.50`** |

---

## Visual Evidence & Interactive Dashboard

- **Interactive Plotly Dashboard**: [`artifacts/dashboard.html`](artifacts/dashboard.html)
- **Executed Notebook**: [`notebooks/bnbor_cross_sell_ranking_study.ipynb`](notebooks/bnbor_cross_sell_ranking_study.ipynb)

<div align="center">
  <img src="images/bnbor_ranking_benchmark.png" alt="BNBOR Ranking Benchmark" width="95%"/>
  <br/>
  <sub>Figure 1: OOT MAP@7, NDCG@7, Recall@3, and HitRate@1 across Popularity, Markov, Implicit ALS, and LightGBM LambdaRank.</sub>
</div>
<br/>
<div align="center">
  <img src="images/bnbor_product_transition_matrix.png" alt="24-Product Banking Transition Matrix" width="88%"/>
  <br/>
  <sub>Figure 2: Empirical monthly transition probabilities P(adopt j at t | holds i at t-1) across the top-12 active banking products.</sub>
</div>
<br/>
<div align="center">
  <img src="images/bnbor_antispam_conversion_frontier.png" alt="Anti-Spam Conversion & Margin Frontier" width="95%"/>
  <br/>
  <sub>Figure 3: Anti-spam precision lift (2.18% -> 4.54%) and commercial margin turnaround (-€59.9K -> +€6.3K).</sub>
</div>

---

## Quickstart & Reproduction

```powershell
.\run.ps1
C:\Users\elmas\AppData\Local\Programs\Python\Python310\python.exe -m pytest -v
```

---

## Scientific Conclusion

> [!IMPORTANT]
> **Key Empirical Findings on `Santander 24 Banking Products` (`115,806` OOT Customers)**:
> 1. **Hybrid Learning-to-Rank Dominates Pure Collaborative Filtering**: Pure Implicit ALS struggles on sparse 24-item retail banking holdings (`MAP@7 = 0.1186`), whereas **LightGBM LambdaRank** combining demographics, Markov product transitions, and ALS latent affinity reaches **`MAP@7 = 0.8309`**, **`NDCG@7 = 0.8731`**, and **`91.28%` Recall@3** (`+18.74` MAP points over popularity).
> 2. **Anti-Spam Discipline Turns a `-€59.9K` Loss Into a `+€6.3K` Profit**: Mass-blasting all `115,806` customers burns `€173.7K` in contact costs for a `2.18%` conversion rate. Capping outreach to the Top-10% highest-intent customers doubles conversion to **`4.54%`**, eliminates **90%** of commercial spam, and swings net margin by **`+€66,202`**.

---

*Author: **Elmas** (`elm-as`) - ElmasCore Data Science Portfolio*
