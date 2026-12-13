"""Additional verification measures (§6): deterministic, probabilistic, reliability and spread.

Input per (case, cell): forecast members -> summarised to
  f   ensemble mean        s2  ensemble variance (ddof 1)     m  member count
  y   observation          c   normal mean (1991–2020)
  pit randomised PIT       pbn, pan  member-count probabilities  cbn, can  normal-sample frequencies
  ocat observed category (0 BN, 1 NN, 2 AN)
Aggregation uses cos(latitude) cell weights and equal case weights (simple pooled measures; the official
CRPSS/RPSS keep the calendar-month aggregation of §6).
"""
from __future__ import annotations

import numpy as np

PIT_BINS = 10
REL_BINS = np.linspace(0, 1, 11)


def case_stats(members: np.ndarray, y: np.ndarray, clim_samples: list, lo, hi, rng) -> dict:
    """members (M, L, C), y (L, C), clim_samples per lead (n, C) -> dict of (L, C) arrays."""
    M = members.shape[0]
    f = members.mean(0)
    s2 = members.var(0, ddof=1)
    below = (members < y[None]).sum(0)
    equal = (members == y[None]).sum(0)
    pit = (below + rng.random(y.shape) * (equal + 1)) / (M + 1)       # randomised rank PIT in (0, 1)
    pbn = (members < lo[None]).mean(0)
    pan = (members > hi[None]).mean(0)
    c = np.stack([s.mean(0) for s in clim_samples])
    cbn = np.stack([(s < lo[l][None]).mean(0) for l, s in enumerate(clim_samples)])
    can = np.stack([(s > hi[l][None]).mean(0) for l, s in enumerate(clim_samples)])
    ocat = np.where(y < lo, 0, np.where(y > hi, 2, 1))
    q90 = np.quantile(members, 0.9, axis=0)
    return {"f": f, "s2": s2, "m": np.full(y.shape, M), "y": y, "c": c, "pit": pit, "pbn": pbn, "pan": pan,
            "cbn": cbn, "can": can, "ocat": ocat, "q90": q90, "fdry": (members < 0.1).mean(0)}


def _w(w, x):
    return np.broadcast_to(w, x.shape)


def summarise(d: dict, w: np.ndarray, var: str) -> dict:
    """d: dict of arrays (N, C) pooled over cases (and leads); w: (C,) cell weights."""
    W = _w(w, d["f"])
    wm = lambda x: float((x * W).sum() / W.sum())
    e = d["f"] - d["y"]
    fa, ya = d["f"] - d["c"], d["y"] - d["c"]
    out = {"bias": wm(e), "mae": wm(np.abs(e)), "rmse": float(np.sqrt(wm(e ** 2)))}
    out["acc"] = float((fa * ya * W).sum() / np.sqrt((fa ** 2 * W).sum() * (ya ** 2 * W).sum()))
    out["msss"] = 1 - wm(e ** 2) / wm(ya ** 2)
    out["maess"] = 1 - out["mae"] / wm(np.abs(ya))            # MAE skill vs the 1991–2020 normal mean
    out.update(tercile_hss(d["pbn"], d["pan"], d["ocat"], W))
    # spread-error ratio with the finite-ensemble factor (M+1)/M
    out["spread_error"] = float(np.sqrt(wm(d["s2"] * (d["m"] + 1) / d["m"])) / np.sqrt(wm(e ** 2)))
    for k, p, cp, ev in (("bn", d["pbn"], d["cbn"], d["ocat"] == 0), ("an", d["pan"], d["can"], d["ocat"] == 2)):
        o = ev.astype(float)
        bs, bsc = wm((p - o) ** 2), wm((cp - o) ** 2)
        out[f"bss_{k}"] = 1 - bs / bsc
        out[f"auc_{k}"] = roc_auc(p.ravel(), ev.ravel(), W.ravel())
        out[f"rel_{k}"] = reliability(p.ravel(), o.ravel(), W.ravel())
        out.update({f"bs_{t}_{k}": v for t, v in brier_decomposition(out[f"rel_{k}"], wm(o)).items()})
    h, _ = np.histogram(d["pit"].ravel(), bins=PIT_BINS, range=(0, 1), weights=W.ravel())
    out["pit_hist"] = (h / h.sum() * PIT_BINS).tolist()          # 1 = flat
    out["pit_dev"] = float(np.sqrt(np.mean((np.asarray(out["pit_hist"]) - 1) ** 2)))
    if var == "prcp":
        out["mae_sqrt"] = wm(np.abs(np.sqrt(np.maximum(d["f"], 0)) - np.sqrt(np.maximum(d["y"], 0))))
        u = d["y"] - d["q90"]
        out["pinball90"] = wm(np.where(u >= 0, 0.9 * u, (0.9 - 1) * u))
        out["dry_freq_bias"] = wm(d["fdry"]) - wm((d["y"] < 0.1).astype(float))
    return out


def roc_auc(p, ev, w) -> float:
    """Weighted ROC area (Mann–Whitney form with ties counted half)."""
    ev = ev.astype(bool)
    if ev.all() or (~ev).all():
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    p, ev, w = p[order], ev[order], w[order]
    # group equal probabilities
    uniq, start = np.unique(p, return_index=True)
    pos = np.add.reduceat(w * ev, start)
    neg = np.add.reduceat(w * ~ev, start)
    cum_neg = np.cumsum(neg) - neg
    auc = (pos * (cum_neg + 0.5 * neg)).sum() / (pos.sum() * neg.sum())
    return float(auc)


def reliability(p, o, w) -> dict:
    idx = np.clip(np.digitize(p, REL_BINS[1:-1]), 0, len(REL_BINS) - 2)
    n = np.bincount(idx, weights=w, minlength=len(REL_BINS) - 1)
    fp = np.bincount(idx, weights=w * p, minlength=len(REL_BINS) - 1)
    fo = np.bincount(idx, weights=w * o, minlength=len(REL_BINS) - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"n": (n / n.sum()).tolist(), "p": (fp / n).tolist(), "o": (fo / n).tolist()}


def brier_decomposition(rel: dict, obar: float) -> dict:
    """Murphy (1973) terms from the binned reliability table: BS ≈ REL − RES + UNC (within-bin variance ignored)."""
    n, p, o = (np.nan_to_num(np.asarray(rel[k], float)) for k in ("n", "p", "o"))
    return {"rel": float((n * (p - o) ** 2).sum()), "res": float((n * (o - obar) ** 2).sum()),
            "unc": float(obar * (1 - obar))}


def tercile_hss(pbn, pan, ocat, W) -> dict:
    """Heidke skill score and percent correct of the most likely tercile (ties: lowest category index).
    Chance agreement uses the forecast and observed marginal frequencies."""
    probs = np.stack([pbn, 1 - pbn - pan, pan])
    fc = probs.argmax(0)
    w = W / W.sum()
    pc = float((w * (fc == ocat)).sum())
    e = float(sum((w * (fc == k)).sum() * (w * (ocat == k)).sum() for k in range(3)))
    return {"pc": pc, "hss": (pc - e) / (1 - e) if e < 1 else float("nan")}


def cell_maps(d: dict) -> dict:
    """Per-cell temporal measures over cases: bias, temporal correlation of anomalies, MSSS. d arrays (N, C)."""
    e = d["f"] - d["y"]
    fa, ya = d["f"] - d["c"], d["y"] - d["c"]
    fa_c, ya_c = fa - fa.mean(0), ya - ya.mean(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = (fa_c * ya_c).sum(0) / np.sqrt((fa_c ** 2).sum(0) * (ya_c ** 2).sum(0))
    return {"bias": e.mean(0), "corr": corr, "msss": 1 - (e ** 2).mean(0) / (ya ** 2).mean(0)}
