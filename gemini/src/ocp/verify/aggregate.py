"""Official §6 aggregation formula, block bootstrap CIs, Holm-Bonferroni, and Benjamini-Hochberg FDR."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass
class AggResult:
    pred_loss: float
    ref_loss: float
    skill: float
    simple_pred_loss: float
    simple_ref_loss: float
    simple_skill: float
    n_cases: int
    n_unique_targets: int
    included_months: list[int]


def aggregate_losses_official(
    df: pd.DataFrame,
    pred_col: str,
    ref_col: str,
    *,
    leads: list[str] | None = None,
    has_source_year: bool = False,
) -> AggResult:
    """Compute official §6 aggregation formula:

    1. Input `df` already holds cos(lat) area-weighted loss per (init, lead[, source_year]).
    2. Average issues targeting the same (valid_start, valid_end); for Exp A (`has_source_year=True`),
       average per (source_year, lead, valid_start, valid_end) -> target_month -> 12 months -> years.
    3. Equal weight across present calendar months (based on valid_start month).
    4. Equal weight across leads.
    5. Skill score LAST: 1 - pred_loss / ref_loss.
    """
    sub = df if leads is None else df[df["lead"].isin(leads)]
    if sub.empty:
        return AggResult(np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 0, 0, [])

    sub = sub.copy()
    sub["target_month"] = sub["valid_start"].astype(str).str.slice(4, 6).astype(int)

    simple_pred = float(sub[pred_col].mean())
    simple_ref = float(sub[ref_col].mean())
    simple_skill = float(1.0 - simple_pred / simple_ref) if simple_ref > 0 else float("nan")

    cols = [pred_col] if pred_col == ref_col else [pred_col, ref_col]
    if has_source_year:
        # Per (source_year, lead, valid_start, valid_end) -> average duplicate issues targeting same date
        by_target = (
            sub.groupby(["source_year", "lead", "target_month", "valid_start", "valid_end"], as_index=False)[cols]
            .mean()
        )
        # Per (source_year, lead, target_month) -> equal month weight per lead -> equal lead weight -> mean over years
        by_ym_lead = by_target.groupby(["source_year", "lead", "target_month"], as_index=False)[cols].mean()
        by_y_lead = by_ym_lead.groupby(["source_year", "lead"], as_index=False)[cols].mean()
        by_y = by_y_lead.groupby("source_year", as_index=False)[cols].mean()
        pred_loss = float(by_y[pred_col].mean())
        ref_loss = float(by_y[ref_col].mean())
        n_unique = int(by_target[["valid_start", "valid_end"]].drop_duplicates().shape[0])
    else:
        by_target = (
            sub.groupby(["lead", "target_month", "valid_start", "valid_end"], as_index=False)[cols].mean()
        )
        by_lead_m = by_target.groupby(["lead", "target_month"], as_index=False)[cols].mean()
        by_lead = by_lead_m.groupby("lead", as_index=False)[cols].mean()
        pred_loss = float(by_lead[pred_col].mean())
        ref_loss = float(by_lead[ref_col].mean())
        n_unique = int(by_target[["valid_start", "valid_end"]].drop_duplicates().shape[0])

    skill = float(1.0 - pred_loss / ref_loss) if ref_loss > 0 else float("nan")
    months = sorted(int(m) for m in sub["target_month"].unique())
    return AggResult(
        pred_loss=pred_loss,
        ref_loss=ref_loss,
        skill=skill,
        simple_pred_loss=simple_pred,
        simple_ref_loss=simple_ref,
        simple_skill=simple_skill,
        n_cases=int(len(sub)),
        n_unique_targets=n_unique,
        included_months=months,
    )


def per_year_official_losses(
    df: pd.DataFrame,
    loss_cols: list[str],
    leads: list[str],
) -> pd.DataFrame:
    """Compute official calendar-balanced loss per hindcast `source_year` for Experiment A year-block bootstrap."""
    sub = df[df["lead"].isin(leads)].copy()
    sub["target_month"] = sub["valid_start"].astype(str).str.slice(4, 6).astype(int)
    by_target = sub.groupby(["source_year", "lead", "target_month", "valid_start", "valid_end"], as_index=False)[
        loss_cols
    ].mean()
    by_ym_lead = by_target.groupby(["source_year", "lead", "target_month"], as_index=False)[loss_cols].mean()
    by_y_lead = by_ym_lead.groupby(["source_year", "lead"], as_index=False)[loss_cols].mean()
    by_y = by_y_lead.groupby("source_year", as_index=False)[loss_cols].mean().sort_values("source_year").reset_index(drop=True)
    return by_y


def bootstrap_paired_diff_exp_a(
    per_year_df: pd.DataFrame,
    col_a: str,
    col_b: str,
    *,
    n_resamples: int = 2000,
    ci_level: float = 0.90,
    seed: int = 20261212,
) -> dict[str, float]:
    """Paired year-block bootstrap of (loss_a - loss_b) on N=24 hindcast years (§4.2, §7)."""
    diff = (per_year_df[col_a] - per_year_df[col_b]).to_numpy(dtype=np.float64)
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diff[idx].mean(axis=1)
    alpha = 1.0 - ci_level
    lo, hi = np.quantile(boot_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    # Two-sided p-value against 0
    p_pos = float(np.mean(boot_means >= 0.0))
    p_neg = float(np.mean(boot_means <= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return {
        "mean_diff": float(diff.mean()),
        "se": float(boot_means.std(ddof=1)),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_value": p_two,
        "n_blocks": n,
    }


def bootstrap_paired_diff_exp_b(
    df: pd.DataFrame,
    col_a: str,
    col_b: str,
    *,
    leads: list[str],
    scale: str,
    block_length: int,
    n_resamples: int = 2000,
    ci_level: float = 0.90,
    seed: int = 20261212,
) -> dict[str, float]:
    """Block bootstrap of official aggregated (loss_a - loss_b) for Experiment B (§4.3, §7).

    - week: moving blocks of consecutive `init` dates (length `block_length`).
    - mon : moving blocks of consecutive target `YYYY-MM` months (all issues targeting each month
            are kept together in that block).
    - Missing calendar months in a resample are handled by averaging present months equally (§7).
    """
    sub = df[df["lead"].isin(leads)].copy()
    sub["target_month"] = sub["valid_start"].astype(str).str.slice(4, 6).astype(int)
    sub["diff"] = sub[col_a].astype(float) - sub[col_b].astype(float)

    # First compute exact point estimate under §6 official formula
    res_a = aggregate_losses_official(sub, col_a, col_b, leads=leads, has_source_year=False)
    point_diff = res_a.pred_loss - res_a.ref_loss

    # Pre-aggregate per (block_id, lead, target_month) for ultra-fast vectorized resampling
    if scale == "week":
        # Group by (init, lead, valid_start, valid_end) -> each init has 1 row per lead
        sub["block_key"] = sub["init"].astype(str)
    elif scale == "mon":
        # Target month YYYYMM groups all issues targeting that calendar month
        sub["block_key"] = sub["valid_start"].astype(str).str.slice(0, 6)
    else:
        raise ValueError(f"Unknown scale: {scale}")

    # Average across issues within each (block_key, lead, target_month, valid_start, valid_end)
    by_t = sub.groupby(["block_key", "lead", "target_month", "valid_start", "valid_end"], as_index=False)["diff"].mean()
    blocks = sorted(by_t["block_key"].unique())
    n_blocks = len(blocks)
    block_to_idx = {b: i for i, b in enumerate(blocks)}
    lead_list = sorted(leads)
    lead_to_idx = {ld: i for i, ld in enumerate(lead_list)}
    n_leads = len(lead_list)

    # Precompute sum & count arrays: shape (n_blocks, n_leads, 12)
    b_sum = np.zeros((n_blocks, n_leads, 12), dtype=np.float64)
    b_cnt = np.zeros((n_blocks, n_leads, 12), dtype=np.float64)
    for row in by_t.itertuples(index=False):
        bi = block_to_idx[row.block_key]
        li = lead_to_idx[row.lead]
        mi = int(row.target_month) - 1
        b_sum[bi, li, mi] += float(row.diff)
        b_cnt[bi, li, mi] += 1.0

    # Circular block bootstrap (preserves equal expected inclusion probability across start/end of series)
    rng = np.random.default_rng(seed)
    L = max(1, int(block_length))
    n_draws = int(np.ceil(n_blocks / L))
    starts = rng.integers(0, n_blocks, size=(n_resamples, n_draws))
    offsets = np.arange(L, dtype=np.int64)
    # Build (n_resamples, n_blocks) index array
    draw_idx = ((starts[:, :, None] + offsets[None, None, :]) % n_blocks).reshape(n_resamples, -1)[:, :n_blocks]

    # Compute official month-equal, lead-equal mean for each resample
    boot_means = np.empty(n_resamples, dtype=np.float64)
    for r in range(n_resamples):
        idx_r = draw_idx[r]
        tot_s = b_sum[idx_r].sum(axis=0)  # (n_leads, 12)
        tot_c = b_cnt[idx_r].sum(axis=0)
        present = tot_c > 0
        # Average present months per lead, then equal across leads
        lead_means = []
        for li in range(n_leads):
            pm = present[li]
            if pm.any():
                lead_means.append(np.mean(tot_s[li, pm] / tot_c[li, pm]))
        boot_means[r] = float(np.mean(lead_means)) if lead_means else np.nan

    alpha = 1.0 - ci_level
    lo, hi = np.nanquantile(boot_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    p_pos = float(np.nanmean(boot_means >= 0.0))
    p_neg = float(np.nanmean(boot_means <= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return {
        "mean_diff": float(point_diff),
        "boot_mean": float(np.nanmean(boot_means)),
        "se": float(np.nanstd(boot_means, ddof=1)),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_value": p_two,
        "n_blocks": n_blocks,
        "block_length": L,
    }


def holm_bonferroni(p_values: Iterable[float]) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values for exploratory multiple comparisons (§7)."""
    p = np.asarray(list(p_values), dtype=np.float64)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def benjamini_hochberg_fdr(p_values: Iterable[float]) -> np.ndarray:
    """Benjamini-Hochberg FDR-adjusted q-values for grid-level score maps (§6)."""
    p = np.asarray(list(p_values), dtype=np.float64)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    q = np.empty(m, dtype=np.float64)
    running_min = 1.0
    for rev_rank in range(m - 1, -1, -1):
        idx = order[rev_rank]
        val = min(1.0, p[idx] * m / (rev_rank + 1))
        running_min = min(running_min, val)
        q[idx] = running_min
    return q
