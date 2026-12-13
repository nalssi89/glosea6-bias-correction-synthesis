"""Skill tables and paired comparisons shared by the report scripts (§6, §7)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .aggregate import Aggregator, paired_bootstrap

GROUPS = {"week": {"W01-02": ["W01", "W02"], "W03-06": ["W03", "W04", "W05", "W06"], "W07-08": ["W07", "W08"]},
          "mon": {"M01-03": ["M01", "M02", "M03"]}}
PRIMARY = {"week": "W03-06", "mon": "M01-03"}
SIMPLICITY = ["M0", "M1", "M2", "M4", "M3", "M5", "M6", "M7", "M8", "M10", "M9"]
LOSS_COLS = ("crps", "crps_nb", "rps", "err", "obs", "fmean", "n_members", "n_fallback", "n_train", "n_src",
             "n_pool", "ref_crps", "ref_crps_emp", "ref_rps", "ref_trend", "ref_dt")
KEY_A = ["init", "lead", "test_year"]
KEY_B = ["init", "lead"]


def agg_exp(exp: str) -> str:
    """Aggregation family: A and A-T average test years first (§6)."""
    return "A" if exp in ("A", "AT") else "B"


def skill(d: pd.DataFrame, exp: str, loss: str, ref: str) -> float:
    f, r = Aggregator(d, agg_exp(exp)).total(d[[loss, ref]].to_numpy())
    return 1 - f / r


def skill_table(df: pd.DataFrame, exp: str, scale: str, loss="crps", ref="ref_crps") -> pd.DataFrame:
    out = {}
    for m, d in df.groupby("method"):
        out[m] = {g: skill(d[d.lead.isin(leads)], exp, loss, ref) for g, leads in GROUPS[scale].items()}
    return pd.DataFrame(out).T


def wide(df: pd.DataFrame, exp: str, value="crps", ref="ref_crps") -> pd.DataFrame:
    """One row per case, one column per method, plus the reference loss."""
    key = KEY_A if exp in ("A", "AT") else KEY_B
    meta = ["target_start", "target_end"]
    w = df.pivot_table(index=key + meta, columns="method", values=value).reset_index()
    r = df.drop_duplicates(key)[key + [ref]]
    return w.merge(r, on=key)


def compare(df: pd.DataFrame, exp: str, scale: str, cand: str, base: str, leads, value="crps", ref="ref_crps",
            n_boot=2000, seed=0) -> dict:
    x = df[df.lead.isin(leads) & df.method.isin([cand, base])]
    w = wide(x, exp, value, ref).dropna(subset=[cand, base])
    return paired_bootstrap(w, cand, base, ref, agg_exp(exp), scale, n_boot=n_boot, seed=seed)


def code_of(label: str, specs: dict) -> str:
    return specs[label].split()[0] if label in specs else label.split("_")[0]


def by_year(df: pd.DataFrame, scale: str, group: str, value="crps", ref="ref_crps") -> pd.DataFrame:
    """A-T: skill per test year (months present only, §4.2)."""
    leads = GROUPS[scale][group]
    out = {}
    for (m, y), d in df[df.lead.isin(leads)].groupby(["method", "test_year"]):
        out.setdefault(m, {})[y] = skill(d, "AT", value, ref)
    return pd.DataFrame(out).T
