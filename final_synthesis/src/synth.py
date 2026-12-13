"""통합 집계 도구: 자료 읽기, 달력 월 균형 평균, 쌍대 순환 블록 부트스트랩, 혼합분포 점수, 신뢰도 진단.

규칙은 final_synthesis/config/evaluation_rule.yaml 에 고정돼 있다.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd(); FS = ROOT / "final_synthesis"; CASES = FS / "results/cases"; CELLS = FS / "work/cells"
PRODUCTS = [("t15m", "week"), ("t15m", "mon"), ("prcp", "week"), ("prcp", "mon")]
PNAME = {("t15m", "week"): "기온 주별", ("t15m", "mon"): "기온 월별", ("prcp", "week"): "강수 주별", ("prcp", "mon"): "강수 월별"}
LEADS = {"week": [f"W{i:02d}" for i in range(1, 9)], "mon": [f"M{i:02d}" for i in range(1, 4)]}
GROUPS = {"week": {"W03": ["W03"], "W03-W06": ["W03", "W04", "W05", "W06"], "W01-W02": ["W01", "W02"], "W07-W08": ["W07", "W08"]},
          "mon": {"M01": ["M01"], "M01-M03": ["M01", "M02", "M03"]}}
TOP = {"week": "W03", "mon": "M01"}; CORE = {"week": "W03-W06", "mon": "M01-M03"}
NBOOT, SEED, BLOCK, DELAY, MIN_PAST = 2000, 20261213, 8, 7, 26
WGRID = np.round(np.arange(0, 1.0001, 0.05), 2)


def final_method():
    """config/final_method.yaml. 05~07번과 03번의 최종 묶음 선택이 모두 이 파일을 읽는다."""
    import yaml
    return yaml.safe_load((FS / "config/final_method.yaml").read_text())


def selection(cfg=None):
    """상품별 최종 선택: 학습 연수(30 = 30년 과거재현이 있으면 30년, 없으면 24년), 평년 혼합 여부, 채점 묶음, 멤버 묶음.

    01_run_models.py가 만든 묶음은 M1, k=0, 고정 적합뿐이다. 다른 값을 설정에 적으면 여기서 멈춘다.
    """
    cfg = cfg or final_method(); c = cfg["common"]; out = {}
    if not (c["method"] == "M1" and int(c["window_k"]) == 0 and c["cumulative"] is False):
        raise ValueError("final_method.yaml의 common은 M1, window_k 0, cumulative false만 실행할 수 있다")
    for v, s in PRODUCTS:
        p = cfg["products"][f"{v}_{s}"]; y = p["training_years"]; mix = p["clim_mix"]
        if y not in (24, 30) or not isinstance(mix, bool): raise ValueError(f"{v}_{s}: training_years는 24 또는 30, clim_mix는 true/false여야 한다")
        if y == 30:      # GPT 운영은 기온 월별만 24년이라 30년 묶음에서 뺀다
            sets = [n for n in ("gpt_op", "gemini_op", "claude_30") if not ((v, s) == ("t15m", "mon") and n == "gpt_op")]
        else:
            sets = ["gpt_m1", "gemini_m1", "claude_m1"]
        out[f"{v}_{s}"] = dict(years=y, mix=mix, base="claude_m1" if y == 24 else sets[0], sets=sets)
    return out


def rows(scale, single=True):
    """보고 순서: 최우선 리드, 핵심 묶음, 참고 묶음, (선택) 개별 리드."""
    g = dict(GROUPS[scale])
    if single:
        for l in LEADS[scale]: g.setdefault(l, [l])
    return g


class Product:
    """한 상품의 발행분 x 리드 배열 (영역 all). sets[name][col] = [n, L]."""

    def __init__(self, var, scale, names):
        self.var, self.scale, self.leads = var, scale, LEADS[scale]
        r = pd.read_csv(CASES / f"ref_{var}_{scale}.csv.gz")
        self.inits = np.sort(r["init"].unique()); self.n = len(self.inits)
        self.date = pd.to_datetime(self.inits.astype(str), format="%Y%m%d")
        self.ref = {reg: self._piv(r[r.region == reg]) for reg in ("all", "south", "north")}
        self.start = self.ref["all"]["target_start"].astype(int); self.end = self.ref["all"]["target_end"].astype(int)
        self.sets = {}
        for nm in names:
            d = pd.read_csv(CASES / f"{nm}_{var}_{scale}.csv.gz")
            self.sets[nm] = {reg: self._piv(d[d.region == reg]) for reg in ("all", "south", "north")}
            assert (self.sets[nm]["all"]["target_start"].astype(int) == self.start).all(), nm
        self.regime = np.where(self.inits < 20221017, "early", np.where(self.inits >= 20260511, "ext", "main"))
        self.agg = Agg(self.start)

    def _piv(self, d):
        out = {}
        for c in d.columns.difference(["init", "lead", "region"]):
            p = d.pivot(index="init", columns="lead", values=c).reindex(index=self.inits, columns=self.leads)
            assert p.notna().all().all(), c
            out[c] = p.values
        return out

    def li(self, leads):
        return [self.leads.index(l) for l in leads]

    def cells(self, name):
        return np.load(CELLS / f"{name}_{self.var}_{self.scale}.npz")


class Agg:
    """달력 월 균형 평균: 같은 목표 기간의 사례 평균 -> 목표 시작월 평균 -> 12개월 평균."""

    def __init__(self, start):
        self.code, self.ns, self.mon, self.cnt = [], [], [], []
        for j in range(start.shape[1]):
            u, c = np.unique(start[:, j], return_inverse=True)
            self.code.append(c); self.ns.append(len(u)); self.mon.append((u // 100) % 100 - 1); self.cnt.append(np.bincount(c))

    def lead(self, v, j, idx=None, balanced=True, repeat=False):
        """repeat=False (기본, 보고서 본문): 재표집에서 같은 목표 기간이 여러 번 뽑혀도 목표 기간 평균에는 한 번만 들어간다.
        repeat=True: 뽑힌 횟수를 그대로 가중으로 쓴다. 목표 기간마다 원자료의 질량이 1이 되도록 발행분에 1/(원래 발행 횟수)를 준다.
        재표집하지 않으면(idx=None) 두 방식의 값은 같다."""
        if idx is None: idx = np.arange(len(v))
        if not balanced: return v[idx].mean()
        c = self.code[j][idx]
        if repeat:
            wt = 1.0 / self.cnt[j][c]; m = self.mon[j][c]
            ms = np.bincount(m, wt * v[idx], 12); mk = np.bincount(m, wt, 12)
            return (ms[mk > 0] / mk[mk > 0]).mean()
        s = np.bincount(c, v[idx], self.ns[j]); k = np.bincount(c, minlength=self.ns[j]); ok = k > 0
        ms = np.bincount(self.mon[j][ok], s[ok] / k[ok], 12); mk = np.bincount(self.mon[j][ok], minlength=12)
        return (ms[mk > 0] / mk[mk > 0]).mean()

    def mean(self, V, js, idx=None, balanced=True, repeat=False):
        return float(np.mean([self.lead(V[:, j], j, idx, balanced, repeat) for j in js]))


def boot_idx(n, block=BLOCK, nboot=NBOOT, seed=SEED):
    rng = np.random.default_rng(seed); nb = int(np.ceil(n / block))
    st = rng.integers(0, n, (nboot, nb))
    return ((st[:, :, None] + np.arange(block)[None, None, :]) % n).reshape(nboot, -1)[:, :n]


def test(P, fn, sel=None, block=BLOCK, balanced=True, repeat=False):
    """fn(mean) -> 통계량. mean(V, leads)는 (재표집한) 균형 평균. 반환: 추정값, 90% 구간, 양측 p값.
    repeat=True이면 재표집에서 뽑힌 횟수를 보존한다 (Agg.lead 참고)."""
    keep = np.arange(P.n) if sel is None else np.flatnonzero(sel)
    agg = P.agg if sel is None else Agg(P.start[keep])
    def stat(idx):
        return fn(lambda V, leads: agg.mean(V[keep], P.li(leads), idx, balanced, repeat))
    est = stat(None)
    bs = np.array([stat(i) for i in boot_idx(len(keep), min(block, len(keep)))])
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return est, float(np.quantile(bs, 0.05)), float(np.quantile(bs, 0.95)), float(min(1.0, max(p, 1 / NBOOT)))


def skill(F, R, leads):
    return lambda mean: 1 - mean(F, leads) / mean(R, leads)


def rel(A, B, leads):
    return lambda mean: 100 * (mean(A, leads) - mean(B, leads)) / mean(B, leads)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); out = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); out[i] = min(1.0, run)
    return out


# ------------------------------------------------------------------ 기후값 혼합
def mix_crps(w, a, b, e, ac, bc):
    return (1 - w) * a + w * ac - 0.5 * ((1 - w) ** 2 * b + 2 * w * (1 - w) * e + w ** 2 * bc)


def mix_terms(P, name):
    s, r = P.sets[name]["all"], P.ref["all"]
    if P.var == "t15m": return s["a"], s["b"], s["e1"], r["a1"], r["b1"]
    return s["a"], s["b"], s["e0"], r["a0"], r["b0"]


def causal_weights(P, name):
    """발행 시점에 검증이 끝난 과거 발행분만으로 정한 혼합 가중 [n, L]. name은 묶음 이름 또는 (a, b, e, ac, bc) 성분."""
    a, b, e, ac, bc = mix_terms(P, name) if isinstance(name, str) else name
    G = np.stack([mix_crps(w, a, b, e, ac, bc) for w in WGRID], -1)          # [n, L, nw]
    end = pd.to_datetime(P.end.astype(str).ravel(), format="%Y%m%d").values.reshape(P.end.shape)
    W = np.full(a.shape, 0.5)
    for i in range(P.n):
        for j in range(a.shape[1]):
            past = end[:, j] + np.timedelta64(DELAY, "D") <= P.date[i].to_datetime64()
            if past.sum() >= MIN_PAST: W[i, j] = WGRID[G[past, j].mean(0).argmin()]
    return W, mix_crps(W, a, b, e, ac, bc), G


# ------------------------------------------------------------------ 신뢰도 진단
def reliability(p, o, w):
    """확률 p와 발생 여부 o (같은 모양), 가중 w. 10개 구간의 신뢰도 곡선 기울기 (가중 최소제곱)."""
    k = np.minimum((p * 10).astype(int), 9).ravel(); w = np.broadcast_to(w, p.shape).ravel()
    n = np.bincount(k, w, 10); sp = np.bincount(k, w * p.ravel(), 10); so = np.bincount(k, w * o.ravel(), 10)
    ok = n > 0; pm = sp[ok] / n[ok]; om = so[ok] / n[ok]; ww = n[ok]
    pbar = np.average(pm, weights=ww); obar = np.average(om, weights=ww)
    return float((ww * (pm - pbar) * (om - obar)).sum() / (ww * (pm - pbar) ** 2).sum())


def diagnostics(P, name, leads, W=None, sel=None):
    """삼분위 신뢰도 기울기(낮음, 높음), 80% 구간 포함률, 퍼짐/오차 비, 평균 오차. W를 주면 기후값 혼합 예측."""
    c, r = P.cells(name), np.load(CELLS / f"ref_{P.var}_{P.scale}.npz")
    js = P.li(leads); ii = np.arange(P.n) if sel is None else np.flatnonzero(sel)
    ix = np.ix_(ii, js)
    pbn, pan, u, cat, w = c["p_bn"][ix], c["p_an"][ix], c["pit"][ix], r["cat"][ix], r["w"]
    if W is not None:
        t = "1" if P.var == "t15m" else "0"; ww = W[ix][:, :, None]
        pbn = (1 - ww) * pbn + ww * r[f"pc{t}_bn"][ix]; pan = (1 - ww) * pan + ww * r[f"pc{t}_an"][ix]
        u = (1 - ww) * u + ww * r[f"pit_c{t}"][ix]
    s = P.sets[name]["all"]
    out = dict(slope_bn=reliability(pbn, cat == 0, w), slope_an=reliability(pan, cat == 2, w),
               cov80=float(np.average(((u >= 0.1) & (u <= 0.9)).mean((0, 1)), weights=w)))
    if W is None:
        m = s["n_members"][ix]
        out["spread_err"] = float(np.sqrt(((1 + 1 / m) * s["var"][ix]).mean() / s["sqerr"][ix].mean()))
    out["bias"] = float(s["err"][ix].mean())
    return out


def mix_rps(P, name, W):
    """혼합 확률의 RPS [n, L] (영역 all)."""
    c, r = P.cells(name), np.load(CELLS / f"ref_{P.var}_{P.scale}.npz")
    t = "1" if P.var == "t15m" else "0"; ww = W[:, :, None]; cat = r["cat"]; w = r["w"]
    f1 = (1 - ww) * c["p_bn"] + ww * r[f"pc{t}_bn"]; f2 = 1 - ((1 - ww) * c["p_an"] + ww * r[f"pc{t}_an"])
    return (((f1 - (cat <= 0)) ** 2 + (f2 - (cat <= 1)) ** 2) * w).sum(-1) / w.sum()
