"""Deliverable fields from the corrected members (§8.3): every statistic comes from the members' empirical
distribution. Also the area-mean summary and the QC invariants."""
from __future__ import annotations

import numpy as np

from ..clim import climatology as CL
from ..grid.domain import Domain

QUANTILES = np.array([0.1, 1 / 3, 0.5, 2 / 3, 0.9])
QUANTILE_NAMES = ["P10", "P33", "P50", "P66", "P90"]
QUALITY_RATIO_UNDEFINED = 1
SPREAD_WARN = 1.2


def fields(members: np.ndarray, clim_samples: list[np.ndarray], var: str) -> dict:
    """members (M, L, C); clim_samples: per lead (n, C). Returns arrays on the 403 cells.

    Members and boundaries are rounded to float32 (the stored precision) before any statistic, so that
    statistics recomputed from the file reproduce the stored ones exactly (QC, §8.3).
    """
    f32 = lambda a: np.asarray(a, np.float32).astype(np.float64)
    members = f32(members)
    clim = f32(np.stack([s.mean(0) for s in clim_samples]))
    lo = f32(np.stack([CL.terciles(s)[0] for s in clim_samples]))
    hi = f32(np.stack([CL.terciles(s)[1] for s in clim_samples]))
    mean = members.mean(0)
    quality = np.zeros(mean.shape, np.int8)
    if var == "t15m":
        anomaly = mean - clim
    else:
        undefined = clim < 0.1
        with np.errstate(invalid="ignore", divide="ignore"):
            anomaly = np.where(undefined, np.nan, 100.0 * mean / clim)
        quality[undefined] = QUALITY_RATIO_UNDEFINED
    probs = CL.category_probs(members, lo, hi)                   # (L, C, 3)
    return {
        "corrected_members": members,
        "ens_mean": mean,
        "anomaly": anomaly,
        "quantiles": np.quantile(members, QUANTILES, axis=0, method="linear"),
        "prob_bn": probs[..., 0], "prob_nn": probs[..., 1], "prob_an": probs[..., 2],
        "clim_mean": clim, "clim_p33": lo, "clim_p66": hi,
        "quality_flag": quality,
    }


def area_summary(members, clim_samples, domain: Domain, var: str, lead_names, valid) -> list[dict]:
    """Member-wise area means, then the same statistics; boundaries from yearly area means (§3.5)."""
    rows = []
    for region in ("all", "south", "north"):
        m = domain.area_mean(members, region)                    # (M, L)
        for l, name in enumerate(lead_names):
            s = domain.area_mean(clim_samples[l], region)        # (n,)
            lo, hi = CL.terciles(s)
            p = CL.category_probs(m[:, l], np.asarray(lo), np.asarray(hi))
            q = np.quantile(m[:, l], QUANTILES, method="linear")
            cm = s.mean()
            anom = m[:, l].mean() - cm if var == "t15m" else (100 * m[:, l].mean() / cm if cm >= 0.1 else np.nan)
            row = {"region": region, "lead": name, "valid_start": valid[l, 0], "valid_end": valid[l, 1],
                   "n_members": m.shape[0], "ens_mean": m[:, l].mean(), "ens_sd": m[:, l].std(ddof=1),
                   "anomaly": anom, "clim_mean": cm, "clim_sd": s.std(ddof=1), "clim_p33": float(lo), "clim_p66": float(hi),
                   "prob_bn": p[0], "prob_nn": p[1], "prob_an": p[2]}
            row.update({k: v for k, v in zip(QUANTILE_NAMES, q)})
            row["spread_ratio"] = row["ens_sd"] / row["clim_sd"] if row["clim_sd"] > 0 else np.nan
            rows.append(row)
    return rows


def qc(f: dict, var: str, atol: float = 1e-4) -> list[str]:
    """QC invariants on the 403-cell fields. Returns a list of failures (empty = pass)."""
    bad = []
    mem = f["corrected_members"]
    if not np.isfinite(mem).all():
        bad.append("non-finite corrected member on a land cell")
    p = np.stack([f["prob_bn"], f["prob_nn"], f["prob_an"]])
    if (p < -1e-9).any() or (p > 1 + 1e-9).any() or not np.allclose(p.sum(0), 1):
        bad.append("probabilities outside [0,1] or not summing to 1")
    if var == "prcp" and (mem < 0).any():
        bad.append("negative precipitation")
    if (np.diff(f["quantiles"], axis=0) < -1e-9).any():
        bad.append("quantiles not monotone")
    if not np.allclose(mem.mean(0), f["ens_mean"], atol=atol):
        bad.append("ens_mean differs from members")
    if not np.allclose(np.quantile(mem, QUANTILES, axis=0, method="linear"), f["quantiles"], atol=atol):
        bad.append("quantiles differ from members")
    pb = CL.category_probs(mem, f["clim_p33"], f["clim_p66"])
    if not (np.allclose(pb[..., 0], f["prob_bn"]) and np.allclose(pb[..., 2], f["prob_an"])):
        bad.append("probabilities differ from member counts")
    return bad
