"""Experiments A (hindcast cross-validation), A-T (time split) and B (independent forecasts), per issue (§4).

Scoring conventions (§6, with the Neon v4.6 review applied):
- A and A-T, member methods: fair CRPS / fair RPS; reference = normal sample, also fair.
- A and A-T, distribution methods (M7, M8): continuous CRPS (Gaussian closed form or 99 quantiles); RPS from
  the distribution's tercile probabilities. Never the fair CRPS of ECC members.
- B: delivered members, empirical CRPS / RPS; reference = normal sample, empirical.
  Column crps_nb ("no member-placement bias") holds fair CRPS for member methods and continuous CRPS for
  distribution methods, because quantile-placed members score better than random members.
- Auxiliary references: ref_trend = trend climatology (linear trend of the training-period observations
  extended to the target year, §4.6; B and A-T); ref_dt = 1991–2020 normals detrended to the target year
  (B, dual interpretation §6); ref_crps_emp = empirical scoring of the A / A-T reference.
- err = area mean of (forecast mean − observation), for the trend diagnosis (§4.2).

A row is one (issue, lead, [test year], method, region).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm

from .. import dates as D
from ..clim import climatology as CL
from ..grid.domain import Domain
from ..io.obs import ObsGrid
from ..methods import matching as MT
from ..methods.base import Method, Target, tie_ranks
from ..methods.spec import Spec
from ..verify import scores as S
from .core import Case, Stack
from .pooling import space_pool

LEVELS = S.quantile_levels(99)
AT_TRAIN = tuple(range(1993, 2017))
AT_TEST = tuple(range(2017, 2022))          # 2022 excluded (overlaps experiment B, §4.2)


@dataclass
class Ctx:
    """Per-issue context computed in the parent process."""
    pooled: dict = field(default_factory=dict)     # label -> {key: (coefs, n_issues)}
    match: np.ndarray | None = None                # (L,) HCST spread factor (temperature)
    seed: int = 20261212


# --- references ------------------------------------------------------------------------------
def normal_block(obs, case, valid, years=CL.NORMAL_YEARS, exclude_test=False):
    """Normal samples for every lead -> list of (n_l, C), list of years, lower/upper terciles (L, C)."""
    samples, yrs = [], []
    for l in range(valid.shape[0]):
        ex = [(D.day(valid[l, 0]), D.day(valid[l, 1]))] if exclude_test else None
        vals, y = CL.sample(obs, case.var, valid[l, 0], valid[l, 1], case.scale, years, ex)[:2]
        samples.append(vals)
        yrs.append(y)
    lo = np.stack([CL.terciles(s)[0] for s in samples])
    hi = np.stack([CL.terciles(s)[1] for s in samples])
    return samples, yrs, lo, hi


def trend_sample(vals: np.ndarray, years: np.ndarray, t_target: float, var: str) -> np.ndarray:
    """Linear trend of a sample (n, C) against its years, residuals moved to the target year."""
    yr = np.asarray(years, float)
    d = yr - yr.mean()
    b = (d[:, None] * (vals - vals.mean(0))).sum(0) / (d ** 2).sum()
    out = vals + b[None] * (t_target - yr)[:, None]
    return np.maximum(out, 0.0) if var == "prcp" else out


def _ref_scores(samples, y, lo, hi, fair):
    crps, crps_emp, rps = [], [], []
    for l, s in enumerate(samples):
        crps.append(S.crps_ensemble(s, y[l], fair=fair))
        crps_emp.append(S.crps_ensemble(s, y[l], fair=False))
        p = CL.category_probs(s, lo[l], hi[l])
        rps.append(S.rps_probs(p, CL.category(y[l], lo[l], hi[l]), fair_m=len(s) if fair else None))
    return np.stack(crps), np.stack(crps_emp), np.stack(rps)


def _crps_samples(samples, y, fair):
    return np.stack([S.crps_ensemble(s, y[l], fair=fair) for l, s in enumerate(samples)])


# --- fitting and prediction ------------------------------------------------------------------
def fit_spec(spec: Spec, m: Method, train, domain: Domain, pooled=None):
    p = m.fit(train)
    if spec.pooled:
        coefs = pooled if pooled is not None else m.param_coefs(p)
        m.set_pooled(p, space_pool(coefs, domain, spec.space))
    return p


def predict_fcst(spec: Spec, m: Method, p, case: Case, target: Target, seed: int):
    """Corrected FCST members; FCST group means of n inside when match=grp<n> (§4.8)."""
    if spec.match.startswith("grp") and m.kind == "member":
        n = int(spec.match[3:])
        means, groups = MT.fcst_groups(target.fcst, case.fcst_members, n)
        tr = tie_ranks(f"{case.init}/grp{n}", case.product, np.arange(len(groups)), means.shape[1], seed)
        mem_g, flags = m.predict(p, Target(means, target.t, tr))
        return MT.restore(mem_g, target.fcst, target.tie_rank, case.var), flags
    return m.predict(p, target)


def _dist_scores(m: Method, params, target, y, lo, hi):
    """Continuous CRPS, tercile RPS and predictive mean of a distribution method."""
    g = m.gaussian(params, target)
    if g is not None:
        mu, sigma = g
        crps = S.crps_gaussian(mu, sigma, y)
        p_bn = norm.cdf((lo - mu) / sigma)
        p_an = 1 - norm.cdf((hi - mu) / sigma)
        mean = mu
    else:
        q = m.ppf(params, target, np.broadcast_to(LEVELS[:, None, None], (len(LEVELS),) + y.shape))
        crps = S.crps_quantiles(q, y, LEVELS)
        p_bn = (q < lo[None]).mean(0)
        p_an = (q > hi[None]).mean(0)
        mean = q.mean(0)
    p = np.stack([p_bn, 1 - p_bn - p_an, p_an], axis=-1)
    return crps, S.rps_probs(p, CL.category(y, lo, hi)), mean


def _hindcast_scores(m, p, target, y, lo, hi):
    """A / A-T scoring of one method on one hindcast test year."""
    if m.kind == "distribution":
        crps, rps, mean = _dist_scores(m, p, target, y, lo, hi)
        return crps, rps, mean, np.zeros(y.shape, np.int8)
    mem, flags = m.predict(p, target)
    crps = S.crps_ensemble(mem, y, fair=True)
    rps = S.rps_probs(CL.category_probs(mem, lo, hi), CL.category(y, lo, hi), fair_m=mem.shape[0])
    return crps, rps, mem.mean(0), flags


def _rows(base, losses: dict, domain: Domain, case: Case, valid, n_members, flags):
    rows = []
    for region in getattr(domain, "region_names", ("all", "south", "north")):
        means = {k: domain.area_mean(v, region) for k, v in losses.items()}
        nfb = (flags[:, domain.regions()[region]] > 0).sum(-1)
        for l in range(len(case.lead_names)):
            r = dict(base)
            r.update(region=region, lead=case.lead_names[l], target_start=valid[l, 0], target_end=valid[l, 1],
                     n_members=n_members, n_fallback=int(nfb[l]))
            r.update({k: float(v[l]) for k, v in means.items()})
            rows.append(r)
    return rows


def _inflated(st: Stack, spec: Spec, ctx: Ctx):
    if spec.match == "infl" and ctx.match is not None:
        return MT.hcst_inflate(st.hcst, ctx.match[None, None, :, None])
    return st.hcst


# --- experiments -----------------------------------------------------------------------------
def run_b(cases: dict, obs: ObsGrid, domain: Domain, specs: list[Spec], ctx: Ctx) -> list[dict]:
    """cases: case_key -> (centre Case, Stack)."""
    case0 = cases[(0, 0, 0)][0]
    y = obs.period(case0.var, D.days(case0.fcst_valid[:, 0]), D.days(case0.fcst_valid[:, 1]))
    samples, yrs, lo, hi = normal_block(obs, case0, case0.fcst_valid)
    ref_crps, _, ref_rps = _ref_scores(samples, y, lo, hi, fair=False)
    t = case0.fcst_t.astype(float)
    tr_samples = [trend_sample(case0.hcst_obs[:, l], case0.hcst_t[:, l], t[l], case0.var) for l in range(len(t))]
    dt_samples = [trend_sample(s, yy, t[l], case0.var) for l, (s, yy) in enumerate(zip(samples, yrs))]
    refs = {"ref_crps": ref_crps, "ref_rps": ref_rps, "ref_trend": _crps_samples(tr_samples, y, False),
            "ref_dt": _crps_samples(dt_samples, y, False)}
    rows = []
    for spec in specs:
        case, st = cases[spec.case_key]
        m = spec.build(case.var)
        pooled, npool = ctx.pooled.get(spec.label, {}).get(case.init, (None, 0))
        p = fit_spec(spec, m, st.train(hcst=_inflated(st, spec, ctx)), domain, pooled)
        target = case.fcst_target(ctx.seed)
        mem, flags = predict_fcst(spec, m, p, case, target, ctx.seed)
        crps = S.crps_ensemble(mem, y)
        rps = S.rps_probs(CL.category_probs(mem, lo, hi), CL.category(y, lo, hi))
        if m.kind == "distribution":
            crps_nb = _dist_scores(m, p, target, y, lo, hi)[0]
        else:
            crps_nb = S.crps_ensemble(mem, y, fair=True)
        base = dict(exp="B", var=case.var, scale=case.scale, init=case.init, method=spec.label,
                    n_train=len(st.years), n_src=len(st.inits), n_pool=npool)
        rows += _rows(base, {"crps": crps, "crps_nb": crps_nb, "rps": rps, "err": mem.mean(0) - y, **refs},
                      domain, case, case.fcst_valid, mem.shape[0], flags)
    return rows


def run_a(cases: dict, obs: ObsGrid, domain: Domain, specs: list[Spec], ctx: Ctx) -> list[dict]:
    """Leave-one-year-out on the hindcast of the centre issue. Training rows (of every issue in the
    window) whose observation periods share a day with the test case are dropped (§4.2)."""
    case0 = cases[(0, 0, 0)][0]
    rows = []
    for i in range(len(case0.hcst_years)):
        year = int(case0.hcst_years[i])
        valid = case0.hcst_valid[i]
        y = case0.hcst_obs[i]
        samples, _, lo, hi = normal_block(obs, case0, valid, exclude_test=True)
        ref_crps, ref_crps_emp, ref_rps = _ref_scores(samples, y, lo, hi, fair=True)
        refs = {"ref_crps": ref_crps, "ref_crps_emp": ref_crps_emp, "ref_rps": ref_rps}
        for spec in specs:
            case, st = cases[spec.case_key]
            s, e = D.days(case.hcst_valid[i, :, 0]).min(), D.days(case.hcst_valid[i, :, 1]).max()
            idx = np.where(st.not_overlapping(s, e))[0]
            assert not np.any((st.src[idx] == 0) & (st.years[idx] == year))
            m = spec.build(case.var)
            pooled, npool = ctx.pooled.get(spec.label, {}).get((case.init, year), (None, 0))
            h = _inflated(st, spec, ctx)
            p = fit_spec(spec, m, st.train(idx, hcst=h), domain, pooled)
            target = Target(h[i], case.hcst_t[i], case.hcst_target(i, ctx.seed).tie_rank)
            crps, rps, mean, flags = _hindcast_scores(m, p, target, y, lo, hi)
            base = dict(exp="A", var=case.var, scale=case.scale, init=case.init, method=spec.label,
                        test_year=year, n_train=len(idx), n_src=len(st.inits), n_pool=npool)
            rows += _rows(base, {"crps": crps, "rps": rps, "err": mean - y, **refs}, domain, case, valid,
                          case.hcst.shape[1], flags)
    return rows


def run_at(cases: dict, obs: ObsGrid, domain: Domain, specs: list[Spec], ctx: Ctx) -> list[dict]:
    """Time split (§4.2): train 1993–2016, test 2017–2021 of a 30-year issue. Normals, terciles, trend
    and normalisation use 1993–2016 observations only (§3.5); test-year observations only score."""
    case0 = cases[(0, 0, 0)][0]
    rows = []
    for i, year in enumerate(case0.hcst_years):
        year = int(year)
        if year not in AT_TEST:
            continue
        valid = case0.hcst_valid[i]
        y = case0.hcst_obs[i]
        samples, yrs, lo, hi = normal_block(obs, case0, valid, years=AT_TRAIN, exclude_test=True)
        ref_crps, ref_crps_emp, ref_rps = _ref_scores(samples, y, lo, hi, fair=True)
        t = case0.hcst_t[i].astype(float)
        trs = [trend_sample(sm, yy, t[l], case0.var) for l, (sm, yy) in enumerate(zip(samples, yrs))]
        refs = {"ref_crps": ref_crps, "ref_crps_emp": ref_crps_emp, "ref_rps": ref_rps,
                "ref_trend": _crps_samples(trs, y, True)}
        for spec in specs:
            case, st = cases[spec.case_key]
            s, e = D.days(case.hcst_valid[i, :, 0]).min(), D.days(case.hcst_valid[i, :, 1]).max()
            idx = np.where(st.not_overlapping(s, e) & np.isin(st.years, AT_TRAIN))[0]
            m = spec.build(case.var)
            pooled, npool = ctx.pooled.get(spec.label, {}).get(case.init, (None, 0))
            h = _inflated(st, spec, ctx)
            p = fit_spec(spec, m, st.train(idx, hcst=h), domain, pooled)
            target = Target(h[i], case.hcst_t[i], case.hcst_target(i, ctx.seed).tie_rank)
            crps, rps, mean, flags = _hindcast_scores(m, p, target, y, lo, hi)
            base = dict(exp="AT", var=case.var, scale=case.scale, init=case.init, method=spec.label,
                        test_year=year, n_train=len(idx), n_src=len(st.inits), n_pool=npool)
            rows += _rows(base, {"crps": crps, "rps": rps, "err": mean - y, "obs": y, "fmean": mean, **refs},
                          domain, case, valid, case.hcst.shape[1], flags)
    return rows
