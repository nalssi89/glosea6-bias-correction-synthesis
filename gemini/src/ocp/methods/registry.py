"""Unified bias-correction method registry with member matching & G2 BCSD wrappers (§4.8, §5.2, §5.4)."""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy import sparse

from ocp.methods.base import FitBundle, PredictOutput, dequantize_prcp_native
from ocp.methods.classic import (
    fit_predict_m0,
    fit_predict_m1,
    fit_predict_m2,
    fit_predict_m3,
    fit_predict_m4,
    fit_predict_m5,
    fit_predict_m6,
)
from ocp.methods.matching import (
    apply_fcst_group_average,
    apply_hcst_spread_restore,
    build_spaced_groups,
    restore_grouped_to_original_members,
)
from ocp.methods.regression import fit_predict_m7, fit_predict_m8, fit_predict_m9, fit_predict_m10

METHOD_REGISTRY: dict[str, Callable[..., PredictOutput]] = {
    "M0": fit_predict_m0,
    "M1": fit_predict_m1,
    "M2": fit_predict_m2,
    "M3": fit_predict_m3,
    "M4": fit_predict_m4,
    "M5": fit_predict_m5,
    "M6": fit_predict_m6,
    "M7": fit_predict_m7,
    "M8": fit_predict_m8,
    "M9": fit_predict_m9,
    "M10": fit_predict_m10,
}


def run_method(
    method_code: str,
    bundle: FitBundle,
    fcst: np.ndarray,
    member_numbers: np.ndarray,
    target_year: float,
    *,
    member_matching: str = "none",  # "none", "hcst_spread_restore", "fcst_group_average"
    spread_ratio: float = 1.0,
    group_n: int = 3,
    dequantize: bool = False,
    prcp_step_mm: float = 6.048,
    init_date: str = "20240101",
    base_seed: int = 20261212,
    method_kwargs: dict[str, Any] | None = None,
) -> PredictOutput:
    """Execute any method M0–M10 with optional §4.8 member matching and §5.3 dequantization."""
    if method_code not in METHOD_REGISTRY:
        raise KeyError(f"Unknown method code: {method_code}")
    fn = METHOD_REGISTRY[method_code]
    kw = dict(method_kwargs or {})

    # M0 and M1 never use member matching (§4.8)
    eff_matching = "none" if method_code in ("M0", "M1") else member_matching

    work_bundle = bundle
    work_fcst = np.asarray(fcst, dtype=np.float64)

    # Optional precipitation dequantization for QM family M3-M6 (§5.3)
    if dequantize and bundle.var == "prcp" and method_code in ("M3", "M4", "M5", "M6"):
        work_bundle = FitBundle(
            **{
                **bundle.__dict__,
                "hcst": dequantize_prcp_native(
                    bundle.hcst,
                    step_mm=prcp_step_mm,
                    seed_tag=f"hcst|{init_date}|{bundle.scale}|{bundle.lead}",
                    base_seed=base_seed,
                ),
            }
        )
        work_fcst = dequantize_prcp_native(
            work_fcst,
            step_mm=prcp_step_mm,
            seed_tag=f"fcst|{init_date}|{bundle.scale}|{bundle.lead}",
            base_seed=base_seed,
        )

    # Apply §4.8 member matching
    if eff_matching == "hcst_spread_restore" and abs(spread_ratio - 1.0) > 1e-6:
        work_bundle = FitBundle(
            **{**work_bundle.__dict__, "hcst": apply_hcst_spread_restore(work_bundle.hcst, spread_ratio)}
        )
        res = fn(
            work_bundle,
            work_fcst,
            member_numbers,
            target_year,
            init_date=init_date,
            base_seed=base_seed,
            **kw,
        )
        res.extra_meta["member_matching"] = {"mode": "hcst_spread_restore", "spread_ratio": round(float(spread_ratio), 4)}
        return res

    if eff_matching == "fcst_group_average" and work_fcst.shape[0] >= 2 * max(2, group_n):
        plan = build_spaced_groups(member_numbers, group_n)
        grouped_fcst = apply_fcst_group_average(work_fcst, plan)
        grouped_ids = np.arange(len(plan.group_sizes), dtype=np.int32)
        res_grp = fn(
            work_bundle,
            grouped_fcst,
            grouped_ids,
            target_year,
            init_date=init_date,
            base_seed=base_seed,
            **kw,
        )
        restored = restore_grouped_to_original_members(
            res_grp.members,
            plan,
            fcst,
            member_numbers,
            init_date=init_date,
            scale=bundle.scale,
            lead=bundle.lead,
            base_seed=base_seed,
        )
        # Restored members come from weighted ECDF inverse -> deterministic quantile assignment!
        return PredictOutput(
            members=np.maximum(restored, 0.0) if bundle.var == "prcp" else restored,
            fallback_flag=res_grp.fallback_flag,
            construction="distributional" if res_grp.construction == "distributional" else "grouped_restored",
            dist_type=res_grp.dist_type,
            dist_mu=res_grp.dist_mu,
            dist_sigma=res_grp.dist_sigma,
            dist_quantiles99=res_grp.dist_quantiles99,
            extra_meta={
                **res_grp.extra_meta,
                "member_matching": {
                    "mode": "fcst_group_average",
                    "n_target": plan.n_target,
                    "n_groups": len(plan.group_sizes),
                    "group_sizes": plan.group_sizes.tolist(),
                    "group_member_numbers": plan.group_member_numbers,
                },
            },
        )

    res = fn(
        work_bundle,
        work_fcst,
        member_numbers,
        target_year,
        init_date=init_date,
        base_seed=base_seed,
        **kw,
    )
    res.extra_meta["member_matching"] = {"mode": "none"}
    return res


def run_g2_bcsd_path(
    method_code: str,
    bundle_107: FitBundle,
    fcst_107: np.ndarray,           # (M, 107)
    member_numbers: np.ndarray,
    target_year: float,
    *,
    clim_mean_107: np.ndarray,      # (107,) ERA5 area-averaged clim mean on 107 native cells
    clim_mean_403: np.ndarray,      # (403,) ERA5 0.25° clim mean on 403 land grids
    clim_max_403: np.ndarray,       # (403,) split-specific ERA5 clim max for 2x cap (§5.4)
    W_g1_active107: sparse.csr_matrix,  # (403, 107) bilinear downscaling weights
    init_date: str = "20240101",
    base_seed: int = 20261212,
    **run_kwargs,
) -> PredictOutput:
    """Path G2 (BCSD comparison path, §5.4):

    1. Bias-correct on the 107 active native GloSea6 cells (ECC already applied inside run_method).
    2. Compute member-wise anomaly (t15m: diff; prcp: ratio with 0.1 mm denominator floor).
    3. Bilinearly interpolate anomalies from 107 native cells to 403 land grids.
    4. Add/multiply ERA5 0.25° climatology; cap prcp at 2x split-specific clim max with flag.
    """
    res_107 = run_method(
        method_code,
        bundle_107,
        fcst_107,
        member_numbers,
        target_year,
        init_date=init_date,
        base_seed=base_seed,
        **run_kwargs,
    )
    W_T = W_g1_active107.T.toarray()  # (107, 403)
    corr_107 = res_107.members        # (M, 107)

    if bundle_107.var == "t15m":
        anom_107 = corr_107 - clim_mean_107[None, :]
        anom_403 = anom_107 @ W_T
        out_403 = anom_403 + clim_mean_403[None, :]
        n_capped = 0
    else:
        denom = np.maximum(clim_mean_107, 0.1)
        ratio_107 = corr_107 / denom[None, :]
        ratio_403 = ratio_107 @ W_T
        out_403 = np.maximum(ratio_403 * clim_mean_403[None, :], 0.0)
        cap = np.maximum(2.0 * clim_max_403, 1.0)
        capped_mask = out_403 > cap[None, :]
        n_capped = int(capped_mask.sum())
        out_403 = np.minimum(out_403, cap[None, :])

    # Map fallback flags conservatively (any contributing native cell flagged -> flag)
    fb_107 = (res_107.fallback_flag > 0).astype(np.float64)
    fb_403 = np.where((fb_107 @ W_T) > 0, 1, 0).astype(np.int8)

    return PredictOutput(
        members=out_403,
        fallback_flag=fb_403,
        construction="distributional" if res_107.construction == "distributional" else res_107.construction,
        extra_meta={**res_107.extra_meta, "path": "G2", "n_prcp_capped": n_capped},
    )
