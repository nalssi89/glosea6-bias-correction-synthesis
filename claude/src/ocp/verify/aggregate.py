"""Official aggregation (§6) and paired block bootstrap (§7).

Rows are cases (issue x lead [x test year]) whose losses are already area-weighted over cells.
Stages (each a mean over the previous stage's groups):
  experiment A:  test years -> (init, lead) -> (lead, target period) -> (lead, target month) -> lead -> all
  experiments B, C:            (lead, target period) -> (lead, target month) -> lead -> all
Months present in the data are averaged with equal weight (12 for a full year; fewer for A-T).
Skill = 1 - mean forecast loss / mean reference loss, computed last.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class Aggregator:
    def __init__(self, df: pd.DataFrame, experiment: str = "B"):
        d = df.reset_index(drop=True)
        target = d["target_start"].astype(str) + "_" + d["target_end"].astype(str)
        month = d["target_start"].astype(str).str[4:6]
        lead = d["lead"].astype(str)
        if experiment == "A":
            stage_keys = [d["init"].astype(str) + "|" + lead, lead + "|" + target, lead + "|" + month, lead]
        else:
            stage_keys = [lead + "|" + target, lead + "|" + month, lead]
        self.n = len(d)
        self.maps = []                    # child index -> parent index, per stage
        child = None
        for keys in stage_keys:
            codes, uniq = pd.factorize(keys)
            if child is None:
                self.maps.append(codes)
            else:
                parent = np.zeros(child, dtype=np.int64)
                parent[prev_codes] = codes
                self.maps.append(parent)
            prev_codes, child = codes, len(uniq)
        self.n_top = child
        self.months = sorted(month.unique())
        self.leads = sorted(lead.unique())

    def total(self, values: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
        """values (R, K) -> (K,) aggregated means. w: row weights (bootstrap multiplicities)."""
        v = np.asarray(values, float)
        if v.ndim == 1:
            v = v[:, None]
        w = np.ones(self.n) if w is None else np.asarray(w, float)
        cur_v, cur_w = v, w
        for idx in self.maps:
            size = idx.max() + 1
            sw = np.bincount(idx, weights=cur_w, minlength=size)
            sv = np.stack([np.bincount(idx, weights=cur_v[:, k] * cur_w, minlength=size) for k in range(v.shape[1])], 1)
            with np.errstate(invalid="ignore", divide="ignore"):
                cur_v = np.where(sw[:, None] > 0, sv / sw[:, None], 0.0)
            cur_w = (sw > 0).astype(float)          # later stages: equal weight to non-empty groups
        tot_w = cur_w.sum()
        return (cur_v * cur_w[:, None]).sum(0) / tot_w if tot_w > 0 else np.full(v.shape[1], np.nan)


def skill(df: pd.DataFrame, loss: str, ref: str, experiment: str = "B") -> float:
    f, r = Aggregator(df, experiment).total(df[[loss, ref]].to_numpy())
    return 1.0 - f / r


def block_ids(df: pd.DataFrame, experiment: str, scale: str) -> np.ndarray:
    """Bootstrap blocks: A = hindcast test year; B/C weekly = issue; B/C monthly = target month (§4.3)."""
    if experiment == "A":
        key = df["test_year"].astype(str)
    elif scale == "week":
        key = df["init"].astype(str)
    else:
        key = df["target_start"].astype(str).str[:6]
    return pd.factorize(key)[0]


def paired_bootstrap(df: pd.DataFrame, cand: str, base: str, ref: str, experiment: str, scale: str,
                     n_boot: int = 2000, seed: int = 0, level: float = 0.90) -> dict:
    """Skill of cand and base, their difference (cand - base, positive = cand better) and the ratio
    (cand loss - base loss) / base loss, with block-bootstrap two-sided intervals."""
    agg = Aggregator(df, experiment)
    vals = df[[cand, base, ref]].to_numpy()
    blocks = block_ids(df, experiment, scale)
    nb = blocks.max() + 1
    F = agg.total(vals)
    point = _stats(F)
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, 3))
    for b in range(n_boot):
        counts = np.bincount(rng.integers(0, nb, nb), minlength=nb).astype(float)
        out[b] = _stats(agg.total(vals, counts[blocks]))
    lo, hi = np.nanpercentile(out, [100 * (1 - level) / 2, 100 * (1 + level) / 2], axis=0)
    names = ["skill_diff", "rel_loss_diff", "skill_cand"]
    res = {f"{k}": point[i] for i, k in enumerate(names)}
    res.update({f"{k}_lo": lo[i] for i, k in enumerate(names)})
    res.update({f"{k}_hi": hi[i] for i, k in enumerate(names)})
    res["skill_base"] = 1 - F[1] / F[2]
    res["n_blocks"] = int(nb)
    return res


def _stats(F):
    c, b, r = F
    return np.array([(b - c) / r, (c - b) / b, 1 - c / r])
