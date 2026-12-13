"""Common bias-correction interface, ECC conversion, shared tie-breaking, and fallback rules (§5.1, §5.3)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np


# Fallback flag codes matching NetCDF output specification (§5.1, §8.3)
FALLBACK_NONE = 0
FALLBACK_ZERO_SPREAD_M1 = 1
FALLBACK_LOW_PRCP_CLIM = 2
FALLBACK_OPT_FAIL_M1 = 3


def deterministic_tie_order(
    member_numbers: np.ndarray,
    *,
    init_date: str,
    scale: str,
    lead: str,
    base_seed: int = 20261212,
) -> np.ndarray:
    """Return a deterministic tie-breaking permutation key per member, shared across ALL grids (§5.1).

    Order depends strictly on (init_date, scale, lead, base_seed, member_number), so permuting the
    input member array order yields identical output once sorted back by original member_number.
    """
    mems = np.asarray(member_numbers, dtype=np.int64)
    keys = np.empty(len(mems), dtype=np.uint64)
    for i, m in enumerate(mems):
        msg = f"{base_seed}|{init_date}|{scale}|{lead}|{int(m)}".encode("utf-8")
        digest = hashlib.blake2b(msg, digest_size=8).digest()
        keys[i] = int.from_bytes(digest, "little", signed=False)
    return keys


def rank_members_shared_ties(
    raw_fcst: np.ndarray,       # (M, G)
    member_numbers: np.ndarray, # (M,)
    *,
    init_date: str,
    scale: str,
    lead: str,
    base_seed: int = 20261212,
) -> np.ndarray:
    """Compute 0-based rank (0..M-1) per grid using shared deterministic tie-breaking across all G grids (§5.1).

    Returns `ranks` of shape (M, G) where `ranks[m, g]` is the rank (0..M-1) of member `m` at grid `g`.
    """
    M, G = raw_fcst.shape
    tie_key = deterministic_tie_order(member_numbers, init_date=init_date, scale=scale, lead=lead, base_seed=base_seed)
    # Broadcast tie_key to (M, G) and lexsort each grid: primary=raw_fcst, secondary=tie_key
    ranks = np.empty((M, G), dtype=np.int32)
    # Vectorized via lexsort over each grid? Even faster: map tie_key to dense rank 0..M-1,
    # then sort on (value, tie_rank) — for 403 grids a compact loop is < 0.2 ms!
    tie_rank = np.argsort(np.argsort(tie_key))
    arange_m = np.arange(M, dtype=np.int32)
    for g in range(G):
        order = np.lexsort((tie_rank, raw_fcst[:, g]))
        ranks[order, g] = arange_m
    return ranks


def ecc_assign_from_quantiles(
    sorted_quantiles: np.ndarray,  # (M, G) sorted ascending along axis 0
    raw_fcst: np.ndarray,          # (M, G)
    member_numbers: np.ndarray,    # (M,)
    *,
    init_date: str,
    scale: str,
    lead: str,
    base_seed: int = 20261212,
) -> np.ndarray:
    """Assign M sorted quantiles to M members according to raw member rank with shared tie-breaking (§5.1)."""
    ranks = rank_members_shared_ties(
        raw_fcst, member_numbers, init_date=init_date, scale=scale, lead=lead, base_seed=base_seed
    )
    G = raw_fcst.shape[1]
    return sorted_quantiles[ranks, np.arange(G)[None, :]]


def dequantize_prcp_native(
    arr: np.ndarray,
    *,
    step_mm: float,
    seed_tag: str,
    base_seed: int = 20261212,
) -> np.ndarray:
    """Optional uniform dequantization within precipitation storage step (§5.3):
    0 -> Uniform[0, step/2), positive -> x + Uniform[-step/2, +step/2], clipped >= 0.
    """
    digest = hashlib.blake2b(f"{base_seed}|{seed_tag}".encode("utf-8"), digest_size=8).digest()
    seed = int.from_bytes(digest, "little", signed=False)
    rng = np.random.default_rng(seed)
    half = 0.5 * step_mm
    is_zero = arr <= 0.0
    noise = np.where(
        is_zero,
        rng.uniform(0.0, half, size=arr.shape),
        rng.uniform(-half, half, size=arr.shape),
    )
    return np.maximum(arr + noise, 0.0)


@dataclass
class FitBundle:
    """Vectorized training data for one (var, scale, lead) across G grids (G=403, 107, 66, or 1)."""
    var: str                        # "t15m" or "prcp"
    scale: str                      # "week" or "mon"
    lead: str                       # e.g. "W03"
    hcst: np.ndarray                # (N_cases, M_h, G) float64
    obs: np.ndarray                 # (N_cases, G) float64
    years: np.ndarray               # (N_cases,) float64 (valid_start year axis, §3.2)
    # Optional extra context for pooled coefficients (52w), spatial pooling, climatology fallback
    clim_obs: np.ndarray | None = None          # (N_clim, G) training-period obs for safe fallback
    region_groups: np.ndarray | None = None     # (G,) int group id (0=all, or 0=south/1=north)
    pooled_corr_hcst_mean: np.ndarray | None = None   # (N_pool, G) standardized hcst ens mean for 52w coeff
    pooled_corr_obs: np.ndarray | None = None         # (N_pool, G) standardized obs for 52w coeff
    pooled_raw_hcst_mean: np.ndarray | None = None    # (N_pool, G)
    pooled_raw_hcst_std: np.ndarray | None = None     # (N_pool, G)
    pooled_raw_obs: np.ndarray | None = None          # (N_pool, G)
    case_weights: np.ndarray | None = None            # (N_cases,) optional year-equal or EWMA weights (Exp C)


@dataclass
class PredictOutput:
    """Standardized output of every bias-correction method (§5.1 + Neon/GPT v4.6 scoring metadata)."""
    members: np.ndarray                     # (M, G) float64 corrected members
    fallback_flag: np.ndarray               # (G,) int8
    # Scoring construction tag (Neon/GPT v4.6): "sample_member" vs "distributional"
    construction: str = "sample_member"
    # Optional continuous distribution metadata for distributional scoring in Exp A (M7-residual, M8-M10)
    dist_type: str | None = None            # "normal", "censored_normal_sqrt", "quantiles99", None
    dist_mu: np.ndarray | None = None       # (G,)
    dist_sigma: np.ndarray | None = None    # (G,)
    dist_quantiles99: np.ndarray | None = None  # (99, G) at p_k = (k - 0.5) / 99
    extra_meta: dict[str, Any] = field(default_factory=dict)
