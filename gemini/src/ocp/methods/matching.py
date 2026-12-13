"""HCST-FCST member reconciliation (§4.8 + Neon/GPT v4.6 weighted-ECDF restoration & causal rules)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ocp.methods.base import rank_members_shared_ties


@dataclass
class GroupingPlan:
    n_target: int
    group_member_indices: list[list[int]]   # indices into 0..M-1
    group_member_numbers: list[list[int]]   # original member numbers per group
    group_sizes: np.ndarray                 # (K,) int, each is n or n+1


def build_spaced_groups(member_numbers: np.ndarray, n: int) -> GroupingPlan:
    """Group M FCST members (ordered by original member number / init time) into K = floor(M/n) spaced groups (§4.8).

    Because adjacent FCST member numbers share closer init times (lag-1 r = 0.47, §2.5),
    we stride by K (mod K) so each group combines distant member numbers.
    Remainder members (M % n) are placed one each into the first `M % n` groups -> size n or n+1.
    """
    mems = np.asarray(member_numbers, dtype=np.int32)
    M = len(mems)
    n_eff = max(1, min(int(n), M))
    K = max(1, M // n_eff)

    # Sort canonical order by member_number so striding separates init times
    order = np.argsort(mems)
    groups_idx: list[list[int]] = [[] for _ in range(K)]
    groups_num: list[list[int]] = [[] for _ in range(K)]
    for pos, orig_i in enumerate(order):
        g = pos % K
        groups_idx[g].append(int(orig_i))
        groups_num[g].append(int(mems[orig_i]))

    sizes = np.array([len(g) for g in groups_idx], dtype=np.int32)
    assert int(sizes.sum()) == M
    return GroupingPlan(
        n_target=n_eff,
        group_member_indices=groups_idx,
        group_member_numbers=groups_num,
        group_sizes=sizes,
    )


def apply_fcst_group_average(fcst: np.ndarray, plan: GroupingPlan) -> np.ndarray:
    """Average FCST (M, G) into grouped members (K, G) according to GroupingPlan."""
    G = fcst.shape[1]
    K = len(plan.group_member_indices)
    out = np.empty((K, G), dtype=np.float64)
    for k, idxs in enumerate(plan.group_member_indices):
        out[k] = np.mean(fcst[idxs], axis=0)
    return out


def restore_grouped_to_original_members(
    corrected_groups: np.ndarray,   # (K, G)
    plan: GroupingPlan,
    raw_fcst: np.ndarray,           # (M, G)
    member_numbers: np.ndarray,     # (M,)
    *,
    init_date: str,
    scale: str,
    lead: str,
    base_seed: int = 20261212,
) -> np.ndarray:
    """Restore K corrected group values back to M original members using weighted ECDF inverse (§4.8 + GPT v4.6 §5).

    Each group j of size s_j gets weight s_j / M. Sorted group values are repeated exactly s_j times
    (the exact inverse of the weighted ECDF at probability levels (r - 0.5) / M for r=1..M),
    preserving the exact weighted mean and exact zero fraction, then assigned by raw FCST member rank
    with shared tie-breaking!
    """
    K, G = corrected_groups.shape
    M = raw_fcst.shape[0]
    sizes = plan.group_sizes
    assert K == len(sizes) and int(sizes.sum()) == M

    # Build (M, G) sorted quantiles via weighted ECDF inverse per grid
    sorted_m = np.empty((M, G), dtype=np.float64)
    for g in range(G):
        vals = corrected_groups[:, g]
        ord_k = np.argsort(vals, kind="mergesort")
        sorted_m[:, g] = np.repeat(vals[ord_k], sizes[ord_k])

    ranks = rank_members_shared_ties(
        raw_fcst, member_numbers, init_date=init_date, scale=scale, lead=lead, base_seed=base_seed
    )
    return sorted_m[ranks, np.arange(G)[None, :]]


def apply_hcst_spread_restore(hcst: np.ndarray, ratio: float | np.ndarray) -> np.ndarray:
    """Inflate within-year HCST member anomalies around each year's ensemble mean by `ratio` (§4.8).

    `hcst` shape: (N_cases, M_h, G). `ratio`: scalar or (G,).
    """
    arr = np.asarray(hcst, dtype=np.float64)
    ens_mean = arr.mean(axis=1, keepdims=True)
    r = np.asarray(ratio, dtype=np.float64)
    if r.ndim == 1:
        r = r[None, None, :]
    return ens_mean + r * (arr - ens_mean)


def estimate_causal_t15m_spread_ratio(
    prior_fcst_stds: list[float],
    prior_hcst_stds: list[float],
    *,
    same_bin_fcst_stds: list[float],
    same_bin_hcst_stds: list[float],
    current_fcst_std: float,
    current_hcst_std: float,
    min_same_bin: int = 3,
    min_any: int = 4,
    clip: tuple[float, float] = (1.0, 3.0),
) -> tuple[float, str]:
    """Causal spread-ratio estimator for temperature (§4.8 + Neon/GPT v4.6 fallback ladder).

    Fallback order (strictly model-only, strictly <= current init):
      1. Same calendar month bin (if >= min_same_bin prior issues)
      2. All prior issues in same regime (if >= min_any prior issues)
      3. Current issue's own FCST/HCST ratio (cold-start day 1 of a regime)
    """
    if len(same_bin_fcst_stds) >= min_same_bin:
        num = float(np.mean(same_bin_fcst_stds + [current_fcst_std]))
        den = float(np.mean(same_bin_hcst_stds + [current_hcst_std]))
        src = "same_month_causal"
    elif len(prior_fcst_stds) >= min_any:
        num = float(np.mean(prior_fcst_stds + [current_fcst_std]))
        den = float(np.mean(prior_hcst_stds + [current_hcst_std]))
        src = "all_prior_causal"
    else:
        num = float(current_fcst_std)
        den = float(current_hcst_std)
        src = "current_issue_coldstart"

    ratio = (num / den) if den > 1e-12 else 1.0
    ratio = float(np.clip(ratio, clip[0], clip[1]))
    return ratio, src


def estimate_causal_prcp_group_n(
    fcst_samples_prior: list[tuple[np.ndarray, np.ndarray]],  # list of (fcst (M,G), member_nums (M,))
    hcst_samples_prior: list[np.ndarray],                     # list of hcst (N_yr, M_h, G)
    candidate_ns: list[int],
    default_n: int,
    *,
    min_samples: int = 3,
) -> tuple[int, dict[str, Any]]:
    """Causally pick precipitation group size `n` matching HCST within-year std & zero-rate (§4.8).

    Uses strictly model data (NO observations) up to current init.
    Objective: minimize |std_ratio - 1| + |zero_rate_fcst_grouped - zero_rate_hcst|.
    """
    if len(fcst_samples_prior) < min_samples:
        return int(default_n), {"source": "default_coldstart", "n_prior": len(fcst_samples_prior)}

    # Target HCST stats (domain-mean std across members, plus grid zero rate)
    hc_stds = [float(np.mean(np.std(h, axis=1, ddof=1))) for h in hcst_samples_prior]
    hc_zrates = [float(np.mean(h <= 0.0)) for h in hcst_samples_prior]
    target_std = float(np.mean(hc_stds))
    target_zr = float(np.mean(hc_zrates))

    best_n = int(default_n)
    best_obj = float("inf")
    scores = {}
    for n in candidate_ns:
        f_stds, f_zrs = [], []
        for fc, mems in fcst_samples_prior:
            plan = build_spaced_groups(mems, n)
            grp = apply_fcst_group_average(fc, plan)
            if grp.shape[0] >= 2:
                f_stds.append(float(np.mean(np.std(grp, axis=0, ddof=1))))
            f_zrs.append(float(np.mean(grp <= 0.0)))
        std_r = (float(np.mean(f_stds)) / target_std) if (f_stds and target_std > 1e-12) else 1.0
        zr = float(np.mean(f_zrs))
        obj = abs(std_r - 1.0) + 2.0 * abs(zr - target_zr)
        scores[int(n)] = {"std_ratio": round(std_r, 4), "zero_rate": round(zr, 4), "obj": round(obj, 4)}
        if obj < best_obj:
            best_obj = obj
            best_n = int(n)

    return best_n, {
        "source": "causal_matched",
        "n_prior": len(fcst_samples_prior),
        "target_hcst_zero_rate": round(target_zr, 4),
        "candidates": scores,
    }
