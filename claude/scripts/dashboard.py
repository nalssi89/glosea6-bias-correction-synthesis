"""Performance dashboard: lead time, season, year, verification measure, region and map views (§6, §9).

Reads the score tables of experiments A, A-T, B (and C, track R when present) and the per-cell arrays of
scripts/verify_full.py, writes ztd-charts specs, renders them to PNG (scale 2, Korean locale) and assembles
dashboard/index.html with one tab per variable x scale and an overview tab. Maps (per-cell skill) use
matplotlib, as allowed for maps with real geography.

  uv run python scripts/dashboard.py [--a-tag main] [--b-tag s1b] [--at-tag stage1a]
"""
from __future__ import annotations

import argparse
import html
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ocp import paths
from ocp.io.obs import ObsGrid
from ocp.verify import metrics as MX
from ocp.verify import tables as T

OUT = paths.CLAUDE / "dashboard"
VAR_KO = {"t15m": "기온", "prcp": "강수"}
SCALE_KO = {"week": "주별", "mon": "월별"}
# forecast targets: 1-month outlook = W03-W06, 3-month outlook = M01-M03; W01-W02 reference, W07-W08 beyond
LEAD_ROLE = {**{l: "참고" for l in ("W01", "W02")}, **{f"W0{i}": "목표" for i in range(3, 7)},
             **{l: "확장" for l in ("W07", "W08")}, **{f"M0{i}": "목표" for i in range(1, 4)}}
GROUP_KO = {"W01-02": "W01–02 참고", "W03-06": "W03–06 목표", "W07-08": "W07–08 확장", "M01-03": "M01–03 목표"}
OUTLOOK_KO = {"week": "1개월 전망", "mon": "3개월 전망"}
TARGET_KO = {"week": "1개월 전망 목표 W03–W06 (W01–W02 참고 · W07–W08 확장)", "mon": "3개월 전망 목표 M01–M03"}
TBAND = {"week": {"type": "band", "x": ["W03", "W06"], "label": "1개월 전망 목표 W03–W06"}}
TARGET_NOTE = "목표 리드: 1개월 전망 W03–W06, 3개월 전망 M01–M03. W01–W02는 참고, W07–W08은 1개월 전망 범위 밖(확장)이다."
REGION_KO = {"all": "전체", "south": "남한", "north": "북한"}
SEASON = {12: "겨울", 1: "겨울", 2: "겨울", 3: "봄", 4: "봄", 5: "봄", 6: "여름", 7: "여름", 8: "여름",
          9: "가을", 10: "가을", 11: "가을"}
SEASONS = ["봄", "여름", "가을", "겨울"]
METRIC_KO = {"crpss": "CRPSS", "crpss_dt": "CRPSS 추세평년", "rpss": "RPSS", "bss_bn": "BSS 평년이하",
             "bss_an": "BSS 평년이상", "roc_bn": "ROC 평년이하", "roc_an": "ROC 평년이상", "hss": "HSS 3분위",
             "acc": "ACC", "msss": "MSSS", "maess": "MAESS"}
EXP_KO = {"A": "실험 A(재예측 교차검증 1993–2016)", "AT": "실험 A-T(2017–2021 블라인드)",
          "B": "실험 B(실예측 2022–2026)"}


# ---------------------------------------------------------------- data

def load(exp, tag, var, scale):
    p = paths.RESULTS / "scores" / f"exp{exp}_{tag}_{var}_{scale}.csv.gz"
    if not p.exists():
        return None
    d = pd.read_csv(p, dtype={"init": str, "target_start": str, "target_end": str})
    d["month"] = d.target_start.str[4:6].astype(int)
    d["season"] = d.month.map(SEASON)
    d["tyear"] = d.target_start.str[:4].astype(int)
    return d


def first(exp, tags, var, scale):
    for t in tags:
        d = load(exp, t, var, scale)
        if d is not None:
            return d, t
    return None, None


def sk(d, exp, loss="crps", ref="ref_crps"):
    if d is None or not len(d) or d[ref].isna().all():
        return np.nan
    d = d.dropna(subset=[loss, ref])
    return float(T.skill(d, exp, loss, ref)) if len(d) else np.nan


def by(d, exp, key, methods, ref="ref_crps", loss="crps"):
    rows = []
    for m in methods:
        x = d[d.method == m]
        for k, g in x.groupby(key):
            rows.append({"method": m, key: k, "value": sk(g, exp, loss, ref)})
    return pd.DataFrame(rows)


def focus_methods(var, scale, b, a, cand):
    """M0, M1, the Stage 1b candidates and the best remaining combinations (at most 5 lines)."""
    key = f"{var}_{scale}"
    out = ["M1"]
    c = cand.get(key, {})
    for k in ("primary", "backup"):
        if c.get(k) and c[k] not in out:
            out.append(c[k])
    src = a if a is not None else b
    grp = T.GROUPS[scale][T.PRIMARY[scale]]
    x = src[(src.region == "all") & src.lead.isin(grp)]
    exp = "A" if a is not None else "B"
    order = sorted(x.method.unique(), key=lambda m: -sk(x[x.method == m], exp))
    for m in order:
        if len(out) >= 4:
            break
        if m not in out and m != "M0":
            out.append(m)
    if "M0" in set(src.method):
        out.append("M0")
    return out


# ---------------------------------------------------------------- chart specs

def card(title, subtitle, takeaway, level="intermediate"):
    return {"title": title, "subtitle": subtitle, "takeaway": takeaway, "level": level}


def line_spec(rows, x, y, series, c, highlight=None, ref=None, fmt="number", height=300, band=None):
    o = {"locale": "ko-KR", "height": height, "format": {"maximumFractionDigits": 3}, "endLabels": True}
    if band:
        o["annotations"] = [band]
    if highlight:
        o["highlight"] = highlight
    if ref is not None:
        o["referenceLines"] = [{"y": r[0], "label": r[1]} for r in ref]
    return {"type": "line", "data": rows, "encoding": {"x": x, "y": y, "series": series}, "options": o, "card": c}


def heat_spec(rows, x, y, value, c, height=None, center=0.0):
    n_y = len({r[y] for r in rows})
    o = {"locale": "ko-KR", "height": height or max(220, 30 * n_y + 90), "showValues": True,
         "format": {"maximumFractionDigits": 2, "minimumFractionDigits": 2}}
    if center is not None:
        o["colorCenter"] = center
        o["legendLabels"] = ["나쁨", "좋음"]
    else:
        o["colorReverse"] = True
        o["legendLabels"] = ["나쁨", "좋음"]
    return {"type": "heatmap", "data": rows, "encoding": {"x": x, "y": y, "value": value}, "options": o, "card": c}


def bar_spec(rows, x, y, c, series=None, line=None, highlight=None, horizontal=False, height=300):
    enc = {"x": x, "y": y}
    if series:
        enc["series"] = series
    o = {"locale": "ko-KR", "height": height, "format": {"maximumFractionDigits": 3}}
    if line is not None:
        o["line"] = line
    if highlight:
        o["highlight"] = highlight
    if horizontal:
        o["orientation"] = "horizontal"
    if series:
        c = dict(c, legend="auto")
    return {"type": "bar", "data": rows, "encoding": enc, "options": o, "card": c}


def rec(df, **rename):
    df = df.rename(columns=rename)
    return json.loads(df.to_json(orient="records", force_ascii=False, double_precision=4))


def best_of(rows, key, val="value", skip=("M0",)):
    r = [x for x in rows if x.get(val) is not None and np.isfinite(x[val]) and x.get(key) not in skip]
    return max(r, key=lambda x: x[val]) if r else None


# ---------------------------------------------------------------- verification arrays

def verify_tables(var, scale, w):
    p = paths.RESULTS / "verify" / f"{var}_{scale}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    labels = [str(s) for s in z["_labels"]]
    L = z["_ref_crps"].shape[1]
    leads = [f"W{i + 1:02d}" for i in range(L)] if scale == "week" else [f"M{i + 1:02d}" for i in range(L)]
    grp = [leads.index(l) for l in T.GROUPS[scale][T.PRIMARY[scale]]]
    keys = ("f", "s2", "m", "y", "c", "pit", "pbn", "pan", "cbn", "can", "ocat", "q90", "fdry")

    def pooled(lab, li):
        d = {k: z[f"{lab}|{k}"][:, li].reshape(-1, z[f"{lab}|{k}"].shape[-1]).astype(float) for k in keys}
        ok = ~np.isnan(d["y"]).any(1)
        return {k: v[ok] for k, v in d.items()}

    summ, by_lead, maps, spatial = {}, {}, {}, {}
    for lab in labels:
        summ[lab] = MX.summarise(pooled(lab, grp), w, var)
        by_lead[lab] = {leads[i]: MX.summarise(pooled(lab, [i]), w, var) for i in range(L)}
        cr = z[f"{lab}|crps"][:, grp].astype(float)
        rf = z["_ref_crps"][:, grp].astype(float)
        ok = ~np.isnan(cr).any((1, 2)) & ~np.isnan(rf).any((1, 2))
        cm = MX.cell_maps(pooled(lab, grp))
        cm["crpss"] = 1 - cr[ok].mean((0, 1)) / rf[ok].mean((0, 1))
        maps[lab] = cm
        if f"{lab}|nd" in z:
            g = lambda k: float(np.nanmean(z[f"{lab}|{k}"][:, grp]))
            sp = {}
            for t in ("", "_shuf"):
                for r in ("all", "south", "north"):
                    sp[f"am_crps_{r}{t}"] = g(f"am_crps_{r}{t}")
                    sp[f"am_se_{r}{t}"] = np.sqrt(g(f"am_s2_{r}{t}") / g(f"am_e2_{r}{t}"))
                sp[f"nd{t}"] = g(f"nd{t}")
                sp[f"pcorr{t}"] = g(f"pcorr{t}")
            sp["nd_obs"] = float(np.nanmean(z["_nd_obs"][:, grp]))
            spatial[lab] = sp
    return {"labels": labels, "leads": leads, "summ": summ, "by_lead": by_lead, "maps": maps, "spatial": spatial,
            "specs": dict(zip(labels, [str(s) for s in z["_specs"]])), "n_init": len(z["_inits"])}


# ---------------------------------------------------------------- maps

SURF = {"light": ("#ffffff", "#1a1817", "#666666"), "dark": ("#14171b", "#ece9e4", "#9c9c9c")}


_GEO = {}


def _geo_lines():
    """Coastline, border and si/do lines from data/geo/korea_lines.json (scripts/prepare_geo.py)."""
    if not _GEO:
        p = paths.CLAUDE / "data" / "geo" / "korea_lines.json"
        _GEO.update(json.loads(p.read_text()) if p.exists() else {})
    return _GEO


def draw_maps(var, scale, vt, dom, show, path):
    _draw_maps(var, scale, vt, dom, show, path, "light")
    path.with_name(path.stem + "_d.png").unlink(missing_ok=True)


def _draw_maps(var, scale, vt, dom, show, path, theme):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bg, ink, ink2 = SURF[theme]
    plt.rcParams.update({"font.family": ["AppleGothic", "sans-serif"], "axes.unicode_minus": False,
                         "text.color": ink, "axes.labelcolor": ink2, "xtick.color": ink2, "ytick.color": ink2,
                         "axes.edgecolor": ink2})
    from matplotlib.colors import LinearSegmentedColormap
    mid = "#e9e9e9" if theme == "light" else "#3a3f45"
    div = LinearSegmentedColormap.from_list("div", ["#2166ac", "#92c5de", mid, "#f4a582", "#b2182b"])
    div2 = LinearSegmentedColormap.from_list("div2", ["#5e3c99", "#b2abd2", mid, "#fdb863", "#e66101"])
    lat, lon = dom.cell_lat, dom.cell_lon
    panels = [(show[0], "crpss", "CRPSS"), (show[0], "corr", "이상값 시간상관"), (show[0], "bias", "평균오차")]
    if len(show) > 1 and show[1] in vt["maps"]:
        panels.append((f"{show[0]}−{show[1]}", "dcrpss", "M1 대비 CRPSS 차이"))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 4.0), dpi=150, facecolor=bg)
    unit = "℃" if var == "t15m" else "mm"
    geo = _geo_lines()
    for ax, (lab, k, ttl) in zip(np.atleast_1d(axes), panels):
        if k == "dcrpss":
            v = vt["maps"][show[0]]["crpss"] - vt["maps"][show[1]]["crpss"]
        else:
            v = vt["maps"][lab][k]
        if k == "corr":
            vmin, vmax, cmap = -1, 1, div
        else:
            a = np.nanpercentile(np.abs(v), 98) or 1
            vmin, vmax, cmap = -a, a, div if k != "bias" else div2
        ax.set_facecolor(bg)
        full = np.full(dom.mask.shape, np.nan)
        full[dom.mask] = v
        sc = ax.pcolormesh(dom.lon, dom.lat, np.ma.masked_invalid(full), cmap=cmap, vmin=vmin, vmax=vmax,
                           shading="nearest", zorder=1)
        for ln in geo.get("admin", []):
            a = np.asarray(ln)
            ax.plot(a[:, 0], a[:, 1], color=ink2, lw=0.4, alpha=0.9, zorder=2)
        for ln in geo.get("coast", []):
            a = np.asarray(ln)
            ax.plot(a[:, 0], a[:, 1], color=ink, lw=0.6, zorder=3)
        ax.set_xlim(lon.min() - 0.4, lon.max() + 0.4)
        ax.set_ylim(lat.min() - 0.4, lat.max() + 0.4)
        ax.set_aspect(1 / np.cos(np.deg2rad(38)))
        ax.set_title(f"{lab}\n{ttl}" + (f" ({unit})" if k == "bias" else ""), fontsize=9, color=ink)
        ax.set_axis_off()
        cb = fig.colorbar(sc, ax=ax, shrink=0.7, pad=0.02)
        cb.outline.set_visible(False)
        cb.ax.tick_params(colors=ink2, labelsize=8)
        cb.ax.yaxis.get_offset_text().set_visible(False)
        cb.ax.set_xticks([])
        cb.ax.xaxis.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, facecolor=bg)
    plt.close(fig)


# ---------------------------------------------------------------- build

def is_wide(name, spec):
    """Charts laid out across both grid columns (and rendered wider)."""
    return name.startswith("ov_score") or (spec["type"] == "heatmap" and len(spec["data"]) > 60)


class Builder:
    def __init__(self, args):
        self.args = args
        self.specs = {}            # name -> spec
        self.sections = {}         # tab -> list of (section title, [items])
        self.tables = {}

    def add(self, tab, section, name, spec, note=None):
        self.specs[name] = spec
        self.sections.setdefault(tab, {}).setdefault(section, []).append(("chart", name, note))

    def add_spec(self, name, spec):
        """A chart used inside a custom panel (not laid out as its own card)."""
        self.specs[name] = spec

    def add_block(self, tab, section, title, sub, body, take=None, first=False, cls="wide"):
        lst = self.sections.setdefault(tab, {}).setdefault(section, [])
        item = ("block", {"title": title, "subtitle": sub, "body": body, "takeaway": take, "cls": cls}, None)
        lst.insert(0, item) if first else lst.append(item)

    def render(self):
        (OUT / "specs").mkdir(parents=True, exist_ok=True)
        (OUT / "charts").mkdir(parents=True, exist_ok=True)
        cli = shutil.which("npx")
        errs = []

        def one(item):
            name, spec = item
            sp = OUT / "specs" / f"{name}.json"
            spec = dict(spec, data=[{k: (None if isinstance(v, float) and not np.isfinite(v) else v)
                                     for k, v in r.items()} for r in spec["data"]])
            self.specs[name] = spec
            sp.write_text(json.dumps(spec, ensure_ascii=False, indent=1))
            width = "1100" if is_wide(name, spec) else "720"
            for theme, suffix in (("light", ""),):
                r = subprocess.run([cli, "-y", "ztd-charts-cli", "render", str(sp), "--out",
                                    str(OUT / "charts" / f"{name}{suffix}.png"), "--scale", "2", "--locale", "ko",
                                    "--theme", theme, "--width", width, "--no-frame"],
                                   cwd="/tmp", capture_output=True, text=True)
                if r.returncode != 0:
                    errs.append(f"{name}{suffix}: {(r.stderr or r.stdout)[-400:]}")

        if (OUT / "charts").exists():
            for p in (OUT / "charts").glob("*.png"):
                p.unlink()
        with ThreadPoolExecutor(6) as ex:
            list(ex.map(one, list(self.specs.items())))
        return errs


def build_vs(B, var, scale, cand, dom, w):
    tab = f"{VAR_KO[var]} {SCALE_KO[scale]}"
    a, a_tag = first("A", [B.args.a_tag, "stage1a", "main"], var, scale)
    at, _ = first("AT", [B.args.at_tag], var, scale)
    b, b_tag = first("B", [B.args.b_tag, "all"], var, scale)
    vt = verify_tables(var, scale, w)
    focus = focus_methods(var, scale, b, a, cand)
    prim = cand.get(f"{var}_{scale}", {}).get("primary") or focus[1]
    grp = T.GROUPS[scale][T.PRIMARY[scale]]
    gname = T.PRIMARY[scale]
    slug = f"{var}_{scale}"
    info = {"tab": tab, "focus": focus, "prim": prim, "a_tag": a_tag, "b_tag": b_tag}
    lead_order = sorted(b.lead.unique()) if b is not None else []

    # ---- lead time
    sec = "① 리드타임별 성능"
    for exp, d in (("B", b), ("A", a)):
        if d is None:
            continue
        ms = [m for m in focus if m in set(d.method)]
        x = by(d[d.region == "all"], exp, "lead", ms)
        rows = rec(x, method="기법", lead="리드", value="CRPSS")
        top = best_of(rec(x[x.lead.isin(grp)].groupby("method", as_index=False).value.mean()), "method")
        B.add(tab, sec, f"{slug}_lead_{exp}", line_spec(
            rows, "리드", "CRPSS", "기법",
            card(f"리드별 CRPSS · {EXP_KO[exp].split('(')[0]}", f"{tab}, {EXP_KO[exp]}, 기준 1991–2020 평년분포",
                 f"목표 {GROUP_KO[gname].split()[0]} 평균 최고 {top['method']} {top['value']:.3f}" if top else "", "basic"),
            highlight=prim, ref=[(0, "평년 수준")], band=TBAND.get(scale)))
        if exp == "B":
            x = by(d[d.region == "all"], exp, "lead", ms, ref="ref_rps", loss="rps")
            B.add(tab, sec, f"{slug}_lead_rpss_B", line_spec(
                rec(x, method="기법", lead="리드", value="RPSS"), "리드", "RPSS", "기법",
                card("리드별 RPSS · 실험 B", f"{tab}, 3분위 확률예측, 2022–2026", "삼분위 범주 확률의 숙련도", "basic"),
                highlight=prim, ref=[(0, "평년 수준")], band=TBAND.get(scale)))
    if vt:
        for key, ttl, refl in (("acc", "이상값 상관(ACC)", None), ("spread_error", "앙상블 퍼짐/오차 비", (1, "이상적 1"))):
            rows = [{"기법": m, "리드": l, ttl: vt["by_lead"][m][l][key]} for m in focus if m in vt["by_lead"]
                    for l in vt["leads"]]
            B.add(tab, sec, f"{slug}_lead_{key}", line_spec(
                rows, "리드", ttl, "기법",
                card(f"리드별 {ttl}", f"{tab}, 실험 B 403격자 통합",
                     "1에 가까울수록 퍼짐이 적정" if key == "spread_error" else "평년 대비 이상값 상관", "intermediate"),
                highlight=prim, ref=[refl] if refl else None, band=TBAND.get(scale)))

    # ---- season
    sec = "② 계절별 성능"
    for exp, d in (("A", a), ("B", b)):
        if d is None:
            continue
        x = d[(d.region == "all") & d.lead.isin(grp)]
        ms = [m for m in (focus if exp == "B" else sorted(set(x.method), key=lambda m: -sk(x[x.method == m], exp)))]
        rows = [{"기법": r.method, "계절": r.season, "CRPSS": r.value} for r in by(x, exp, "season", ms).itertuples()]
        rows.sort(key=lambda r: (ms.index(r["기법"]), SEASONS.index(r["계절"])))
        best = {}
        for r in rows:
            if r["기법"] != "M0" and np.isfinite(r["CRPSS"]):
                best[r["계절"]] = max(best.get(r["계절"], -9), r["CRPSS"])
        hard = min(best, key=best.get) if best else ""
        B.add(tab, sec, f"{slug}_season_{exp}", heat_spec(
            rows, "계절", "기법", "CRPSS",
            card(f"계절별 CRPSS · {EXP_KO[exp].split('(')[0]}", f"{tab} {gname}, {EXP_KO[exp]}",
                 f"가장 어려운 계절은 {hard}" if hard else "")))
    if b is not None:   # 12 calendar months (target start month), experiment B
        ms = [m for m in focus if m in set(b.method)]
        x = by(b[(b.region == "all") & b.lead.isin(grp)], "B", "month", ms).sort_values(["method", "month"])
        rows = [{"기법": r.method, "월": f"{int(r.month)}월", "CRPSS": r.value} for r in x.itertuples()]
        y = x[x.method == prim]
        take = (f"{prim} 최고 {int(y.loc[y.value.idxmax(), 'month'])}월 {y.value.max():+.2f}, "
                f"최저 {int(y.loc[y.value.idxmin(), 'month'])}월 {y.value.min():+.2f}") if len(y.dropna()) else ""
        B.add(tab, sec, f"{slug}_month_B", line_spec(
            rows, "월", "CRPSS", "기법",
            card("달력월별 CRPSS · 실험 B", f"{tab} {gname}, 목표기간 시작 월, 2022–2026 (달마다 발행 약 19회)",
                 take, "intermediate"), highlight=prim, ref=[(0, "평년 수준")]))

    # ---- year
    sec = "③ 연도별 성능"
    if b is not None:
        ms = [m for m in focus if m in set(b.method)]
        x = by(b[(b.region == "all") & b.lead.isin(grp)], "B", "tyear", ms)
        x["tyear"] = x.tyear.astype(str)
        B.add(tab, sec, f"{slug}_year_B", line_spec(
            rec(x, method="기법", tyear="연도", value="CRPSS"), "연도", "CRPSS", "기법",
            card("목표연도별 CRPSS · 실험 B", f"{tab} {gname}, 2022–2026 실예측 (2026은 11월까지)",
                 "연도별 변동이 커 표본 5개 해로 판단은 조심", "basic"), highlight=prim, ref=[(0, "평년 수준")]))
    if a is not None:
        ms = [m for m in focus if m in set(a.method)]
        x = by(a[(a.region == "all") & a.lead.isin(grp)], "A", "test_year", ms)
        x["test_year"] = x.test_year.astype(str)
        B.add(tab, sec, f"{slug}_year_A", line_spec(
            rec(x, method="기법", test_year="연도", value="CRPSS"), "연도", "CRPSS", "기법",
            card("시험연도별 CRPSS · 실험 A", f"{tab} {gname}, 1993–2016 한 해 빼기 교차검증",
                 "후반부로 갈수록 온난화로 평년 대비 숙련도가 커짐", "intermediate"), highlight=prim,
            ref=[(0, "평년 수준")]))
    if at is not None:
        ms = [m for m in focus if m in set(at.method)]
        x = at[(at.region == "all") & at.lead.isin(grp)]
        yy = by(x, "AT", "test_year", ms)
        tr = by(x[x.method == "M1"], "AT", "test_year", ["M1"], loss="ref_trend")
        tr["method"] = "추세 기후값"
        yy = pd.concat([yy, tr])
        yy["test_year"] = yy.test_year.astype(str)
        B.add(tab, sec, f"{slug}_year_AT", line_spec(
            rec(yy, method="기법", test_year="연도", value="CRPSS"), "연도", "CRPSS", "기법",
            card("시험연도별 CRPSS · 실험 A-T", f"{tab} {gname}, 학습 1993–2016 → 시험 2017–2021, 기준 1993–2016 기후",
                 "추세 기후값을 넘어야 모델 정보가 쓸모 있음", "intermediate"), highlight=prim,
            ref=[(0, "1993–2016 기후")]))

    # ---- verification measures
    sec = "④ 검증방법별 성능"
    if vt:
        rows = []
        crpss_b = {}
        for m in vt["labels"]:
            s = vt["summ"][m]
            bb = b[(b.method == m) & (b.region == "all") & b.lead.isin(grp)] if b is not None else None
            vals = {"crpss": sk(bb, "B"), "crpss_dt": sk(bb, "B", ref="ref_dt"), "rpss": sk(bb, "B", "rps", "ref_rps"),
                    "bss_bn": s["bss_bn"], "bss_an": s["bss_an"], "roc_bn": 2 * s["auc_bn"] - 1,
                    "roc_an": 2 * s["auc_an"] - 1, "hss": s["hss"], "acc": s["acc"], "msss": s["msss"],
                    "maess": s["maess"]}
            crpss_b[m] = vals["crpss"]
            rows += [{"기법": m, "지표": METRIC_KO[k], "값": v} for k, v in vals.items()]
        order = sorted(vt["labels"], key=lambda m: -np.nan_to_num(crpss_b[m], nan=-9))
        rows.sort(key=lambda r: (order.index(r["기법"]), list(METRIC_KO.values()).index(r["지표"])))
        B.add(tab, sec, f"{slug}_metrics", heat_spec(
            rows, "지표", "기법", "값",
            card("검증지표 종합표", f"{tab} {gname}, 실험 B 2022–2026, ROC는 2×AUC−1",
                 f"CRPSS 1위 {order[0]}, 모든 지표는 0이 평년 수준", "intermediate")),
            note="CRPSS·RPSS는 공식 집계식(영역→기간→월→리드), 나머지는 403격자·전 사례 통합값이다. "
                 "ACC·MSSS·MAESS·BSS의 기준은 1991–2020 평년이라 온난화 추세만으로도 양수가 나올 수 있다. "
                 "CRPSS 추세평년은 평년을 목표연도까지 추세 보정한 기준이라 추세 효과를 뺀 숙련도다. "
                 "HSS는 가장 확률이 높은 3분위 범주의 적중을 우연 일치와 비교한 값이다.")
        # per-lead heatmaps (method × lead) for the main categorical and deterministic measures
        for key, ttl, ctr, take in (("bss_bn", "BSS 평년이하", 0.0, "저온·소우 범주 확률의 숙련도"),
                                    ("bss_an", "BSS 평년이상", 0.0, "고온·다우 범주 확률의 숙련도"),
                                    ("acc", "ACC 이상값 상관", 0.0, "앙상블평균 이상값과 관측 이상값의 상관"),
                                    ("mae", "MAE", None, "앙상블평균 절대오차, 작을수록 좋음")):
            ms = [m for m in focus if m in vt["by_lead"]]
            rows = [{"기법": m, "리드": l, ttl: vt["by_lead"][m][l][key]} for m in ms for l in vt["leads"]]
            unit = "" if key != "mae" else (" (°C)" if var == "t15m" else " (mm)")
            B.add(tab, sec, f"{slug}_ld_{key}", heat_spec(
                rows, "리드", "기법", ttl,
                card(f"리드별 {ttl}{unit}", f"{tab}, 실험 B 2022–2026, 403격자 통합", take, "intermediate"),
                center=ctr))
        # reliability (above / below normal)
        for k, nm in (("an", "평년이상"), ("bn", "평년이하")):
            rows = []
            for m in focus:
                if m not in vt["summ"] or m == "M0":
                    continue
                r = vt["summ"][m][f"rel_{k}"]
                for i, (o, n) in enumerate(zip(r["o"], r["n"])):
                    ok = n and n > 0.005 and o == o
                    rows.append({"기법": m, "예측확률": f"{(i + 0.5) / 10:.2f}", "관측빈도": round(o, 3) if ok else None})
            rows += [{"기법": "완전 신뢰", "예측확률": f"{(i + 0.5) / 10:.2f}", "관측빈도": (i + 0.5) / 10}
                     for i in range(10)]
            B.add(tab, sec, f"{slug}_rel_{k}", line_spec(
                rows, "예측확률", "관측빈도", "기법",
                card(f"신뢰도 곡선 · {nm}", f"{tab} {gname}, 표본 0.5% 미만 구간 제외",
                     "대각선에 가까울수록 확률이 믿을 만함", "intermediate"), highlight=prim))
        # PIT histogram
        rows = [{"기법": m, "PIT 구간": f"{i / 10:.1f}", "상대빈도": v}
                for m in focus if m in vt["summ"] for i, v in enumerate(vt["summ"][m]["pit_hist"])]
        B.add(tab, sec, f"{slug}_pit", bar_spec(
            rows, "PIT 구간", "상대빈도", card("PIT 히스토그램", f"{tab} {gname}, 1이면 평평(보정 완벽)",
                                            "U자는 퍼짐 부족, 기울면 편향", "intermediate"),
            series="기법", line=1, highlight=prim))
        # spread/error and ROC
        rows = [{"기법": m, "퍼짐/오차": vt["summ"][m]["spread_error"]} for m in order]
        B.add(tab, sec, f"{slug}_spread", bar_spec(
            rows, "기법", "퍼짐/오차", card("앙상블 퍼짐/오차 비", f"{tab} {gname}, 유한앙상블 보정 (M+1)/M",
                                         "1보다 작으면 과신, 크면 과소신뢰", "intermediate"),
            line=1, highlight=prim, horizontal=True, height=max(260, 24 * len(order) + 80)))
        if var == "prcp":
            rows = []
            for m in order:
                s = vt["summ"][m]
                rows += [{"기법": m, "지표": "√강수 MAE", "값": s["mae_sqrt"]},
                         {"기법": m, "지표": "P90 핀볼손실", "값": s["pinball90"]},
                         {"기법": m, "지표": "무강수 빈도편차(절댓값)", "값": abs(s["dry_freq_bias"])}]
            B.add(tab, sec, f"{slug}_prcp_extra", heat_spec(
                rows, "지표", "기법", "값",
                card("강수 전용 지표", f"{tab} {gname}, 작을수록 좋음(편차는 0이 최적)",
                     "극값(P90)과 무강수 빈도까지 함께 확인", "intermediate"), center=None))
        # deterministic table (html)
        th = "".join(f"<th>{h}</th>" for h in ["기법", "설정", "편차", "MAE", "RMSE", "ACC", "MSSS", "퍼짐/오차",
                                                "PIT 이탈"])
        trs = "".join(
            f"<tr{' class=hl' if m == prim else ''}><td>{html.escape(m)}</td><td><code>{html.escape(vt['specs'][m])}"
            f"</code></td>" + "".join(f"<td>{vt['summ'][m][k]:+.3f}</td>" for k in
                                       ("bias", "mae", "rmse", "acc", "msss", "spread_error", "pit_dev")) + "</tr>"
            for m in order)
        B.add_block(tab, sec, "결정론·보정 지표 표", f"{tab} {gname}, 실험 B, 단위 {'°C' if var == 't15m' else 'mm'}"
                    " (ACC·MSSS 기준 1991–2020 평년)",
                    f"<div class=tbl><table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div>")

    # ---- region and CI
    sec = "⑤ 남북·유의성"
    if b is not None:
        x = b[b.lead.isin(grp)]
        ms = sorted(set(x.method), key=lambda m: -sk(x[(x.method == m) & (x.region == "all")], "B"))
        rows = [{"기법": m, "영역": REGION_KO[r], "CRPSS": sk(x[(x.method == m) & (x.region == r)], "B")}
                for m in ms for r in ("all", "south", "north")]
        B.add(tab, sec, f"{slug}_region_B", heat_spec(
            rows, "영역", "기법", "CRPSS", card("남한·북한 CRPSS · 실험 B", f"{tab} {gname}, 2022–2026",
                                             "남북 어느 쪽도 M1보다 크게 나쁘지 않아야 함")))
        rows = []
        if "M1" in set(x.method):
            xa = x[x.region == "all"]
            for m in ms:
                if m in ("M1", "M0"):
                    continue
                r = T.compare(xa, "B", scale, m, "M1", grp, n_boot=B.args.n_boot)
                rows.append({"기법": m, "90% 하한": r["skill_diff_lo"], "90% 상한": r["skill_diff_hi"]})
            B.add(tab, sec, f"{slug}_ci_B", {
                "type": "dumbbell", "data": rows, "encoding": {"label": "기법", "start": "90% 하한", "end": "90% 상한"},
                "options": {"locale": "ko-KR", "zero": True, "sort": True, "highlight": prim,
                            "labels": ["90% 하한", "90% 상한"], "height": max(240, 26 * len(rows) + 90),
                            "format": {"maximumFractionDigits": 3}},
                "card": card("M1 대비 CRPSS 차이의 90% 신뢰구간", f"{tab} {gname}, 실험 B 블록 붓스트랩 "
                             f"{B.args.n_boot}회", "구간 전체가 0보다 크면 M1보다 유의하게 나음", "advanced")})
    if a is not None:
        x = a[a.lead.isin(grp)]
        ms = sorted(set(x.method), key=lambda m: -sk(x[(x.method == m) & (x.region == "all")], "A"))
        rows = [{"기법": m, "영역": REGION_KO[r], "CRPSS": sk(x[(x.method == m) & (x.region == r)], "A")}
                for m in ms for r in ("all", "south", "north")]
        B.add(tab, sec, f"{slug}_region_A", heat_spec(
            rows, "영역", "기법", "CRPSS", card("남한·북한 CRPSS · 실험 A", f"{tab} {gname}, 재예측 1993–2016",
                                             "기법 순서는 전체 CRPSS 순")))

    # ---- maps
    if vt:
        sec = "⑥ 공간 분포"
        (OUT / "maps").mkdir(parents=True, exist_ok=True)
        show = [prim] + (["M1"] if prim != "M1" else [])
        if prim in vt["maps"]:
            draw_maps(var, scale, vt, dom, show, OUT / "maps" / f"{slug}.png")
            m1 = vt["maps"].get("M1")
            gain = float(np.nanmean(vt["maps"][prim]["crpss"] - m1["crpss"] > 0)) if m1 is not None and prim != "M1" else None
            B.add_block(tab, sec, "격자별 검증 지도", f"{tab} {gname}, 실험 B {vt['n_init']}회 발행, {prim} 기준. "
                        "경계: 해안선 Natural Earth 10m, 시도 통계청 2018, 북한 도 geoBoundaries",
                        f"<img src='maps/{slug}.png' alt='{html.escape(tab)} 격자별 CRPSS, 시간상관, 평균오차 지도' "
                        f"loading=lazy>",
                        take=(f"{prim}가 M1보다 나은 격자 {gain:.0%}" if gain is not None else
                              "격자별 CRPSS·이상값 시간상관·평균오차"))
        sec = "⑦ 공간 일관성 (§5.4)"
        sp = vt["spatial"]
        ms = [m for m in focus if m in sp and m != "M0"]
        if ms:
            rows = [{"구분": f"{m} {REGION_KO[r]}", "멤버": nm, "영역평균 CRPS": sp[m][f"am_crps_{r}{t}"]}
                    for m in ms for r in ("all", "south", "north") for t, nm in (("", "보정 멤버"), ("_shuf", "섞은 대조군"))]
            gain = 1 - sp[prim]["am_crps_all"] / sp[prim]["am_crps_all_shuf"] if prim in sp else np.nan
            B.add(tab, sec, f"{slug}_spatial_am", bar_spec(
                rows, "구분", "영역평균 CRPS", card(
                    "영역평균 계열의 CRPS: 보정 멤버 대 섞은 대조군", f"{tab} {gname}, 멤버별 면적가중 평균 후 채점 (작을수록 좋음)",
                    f"{prim}의 공간 구조가 영역평균 CRPS를 {gain:.0%} 줄임" if gain == gain else "", "advanced"),
                series="멤버", highlight="보정 멤버", height=340),
                note="섞은 대조군은 격자마다 멤버 순서를 따로 섞은 산출물이다. 격자별 점수는 같고 격자 간 공간 구조만 깨진다.")
            rows = []
            for m in ms:
                rows += [{"구분": m, "자료": "보정 멤버", "인접 격자 차": sp[m]["nd"]},
                         {"구분": m, "자료": "섞은 대조군", "인접 격자 차": sp[m]["nd_shuf"]}]
            unit = "°C" if var == "t15m" else "mm"
            ndo = sp[ms[0]]["nd_obs"]
            B.add(tab, sec, f"{slug}_spatial_nd", bar_spec(
                rows, "구분", "인접 격자 차", card(
                    f"인접 격자 간 평균 절대차 ({unit})", f"{tab} {gname}, 선은 관측 {ndo:.3g}",
                    "관측에 가까울수록 실제 같은 공간 구조", "advanced"),
                series="자료", line=ndo, highlight="보정 멤버", height=300))
            rows = [{"구분": m, "자료": nm, "패턴상관": sp[m][f"pcorr{t}"]}
                    for m in ms for t, nm in (("", "보정 멤버"), ("_shuf", "섞은 대조군"))]
            B.add(tab, sec, f"{slug}_spatial_pc", bar_spec(
                rows, "구분", "패턴상관", card(
                    "멤버별 아노말리 공간 패턴상관", f"{tab} {gname}, 멤버 평균, 면적가중 중심화",
                    "멤버가 관측 아노말리 패턴을 얼마나 닮았는지", "advanced"),
                series="자료", highlight="보정 멤버", height=300))

    # ---- G2 path (exploratory)
    g2 = load("B", "g2", var, scale)
    if g2 is not None and b is not None:
        sec = "⑧ 경로 G1 대 G2 (탐색)"
        rows = []
        for lab in sorted(set(g2.method)):
            m = lab[:-3]
            if m not in set(b.method):
                continue
            for path_, d in (("G1 보간 후 보정", b[b.method == m]), ("G2 보정 후 상세화", g2[g2.method == lab])):
                for g, ll in T.GROUPS[scale].items():
                    rows.append({"구분": f"{m} {g}", "경로": path_,
                                 "CRPSS": sk(d[(d.region == "all") & d.lead.isin(ll)], "B")})
        if rows:
            B.add(tab, sec, f"{slug}_g2", bar_spec(
                rows, "구분", "CRPSS", card("경로별 CRPSS · 실험 B", f"{tab}, G2는 해역 포함 ERA5를 N216 격자로 면적평균해 학습",
                                          "운영 경로는 G1 고정, G2는 비교용", "advanced"),
                series="경로", highlight="G1 보간 후 보정", height=320))
    info["vt"] = vt
    info["a"], info["b"], info["at"] = a, b, at
    return info


def build_overview(B, infos, cand):
    tab = "종합"
    sec = "① 기법 × 변수 스코어카드"
    for exp in ("A", "B"):
        rows, ms_all = [], set()
        for (var, scale), inf in infos.items():
            d = inf["a"] if exp == "A" else inf["b"]
            if d is None:
                continue
            col = f"{VAR_KO[var]}{SCALE_KO[scale][0]} {T.PRIMARY[scale]}"
            x = d[(d.region == "all") & d.lead.isin(T.GROUPS[scale][T.PRIMARY[scale]])]
            for m in sorted(set(x.method)):
                rows.append({"기법": m, "구분": col, "CRPSS": sk(x[x.method == m], exp)})
                ms_all.add(m)
        if not rows:
            continue
        df = pd.DataFrame(rows)
        cols = list(dict.fromkeys(df["구분"]))
        g = df.groupby("기법").CRPSS.agg(["mean", "count"])
        # methods covering every column first (fair ranking), then by mean skill
        order = list(g.sort_values(["count", "mean"], ascending=[False, False]).index)
        rows.sort(key=lambda r: (order.index(r["기법"]), cols.index(r["구분"])))
        tops = []
        for v in ("기온", "강수"):
            x = df[df["구분"].str.startswith(v)]
            n = x["구분"].nunique()
            x = x.groupby("기법").CRPSS.agg(["mean", "count"])
            x = x[x["count"] == n]["mean"]  # only methods scored on both scales
            if len(x):
                tops.append(f"{v} 1위 {x.idxmax()} {x.max():+.3f}")
        B.add(tab, sec, f"ov_score_{exp}", heat_spec(
            rows, "구분", "기법", "CRPSS",
            card(f"CRPSS 스코어카드 · {EXP_KO[exp].split('(')[0]}", EXP_KO[exp] + ", 주별 W03-06·월별 M01-03",
                 ", ".join(tops), "intermediate")),
            note="빈칸은 그 변수에 적용하지 않는 조합(예: 기온 전용 퍼짐 복원, 강수 전용 역양자화)이다.")
    # lead-group overview: primary method by lead group for all four
    sec = "② 리드 그룹별 비교"
    rows = []
    for (var, scale), inf in infos.items():
        b = inf["b"]
        if b is None:
            continue
        for g, ll in T.GROUPS[scale].items():
            for m in ("M1", inf["prim"]):
                rows.append({"기법": "주 후보" if m == inf["prim"] and m != "M1" else m,
                             "구분": f"{VAR_KO[var]} {GROUP_KO[g]}", "CRPSS": sk(b[(b.method == m) & (b.region == "all")
                                                                         & b.lead.isin(ll)], "B")})
    if rows:
        B.add(tab, sec, "ov_groups", bar_spec(
            rows, "구분", "CRPSS", card("리드 그룹별 CRPSS · 실험 B", "Stage 1b 주 후보와 운영 M1, 2022–2026 실예측. 목표는 W03–06·M01–03",
                                      _groups_take(rows), "basic"),
            series="기법", highlight="주 후보", horizontal=True, height=460))
    # track R
    p = paths.RESULTS / "track_r" / "track_r_scores.csv.gz"
    if p.exists():
        sec = "③ 기존 방식(Pre_Task) 비교"
        d = pd.read_csv(p, dtype={"init": str, "target_start": str, "target_end": str})
        d = d[d.period != "2022"] if "period" in d else d
        rows = []
        for var, scale in [(v, s) for v in paths.VARS for s in paths.SCALES]:
            x = d[(d["var"] == var) & (d["scale"] == scale)]
            for g, ll in T.GROUPS[scale].items():
                for m in ("RAW", "Pre_Task"):
                    y = x[(x.method == m) & x.lead.isin(ll)]
                    rows.append({"방식": "보정 전" if m == "RAW" else "Pre_Task", "구분": f"{VAR_KO[var]} {GROUP_KO[g]}",
                                 "CRPSS": sk(y, "B")})
        B.add(tab, sec, "ov_track_r", bar_spec(
            rows, "구분", "CRPSS", card("Pre_Task 재현 검증 (트랙 R)", "KMA 62지점 평균, 2023–2026",
                                      "기온은 Pre_Task가 개선, 강수는 보정 전보다 오히려 낮음", "basic"),
            series="방식", highlight="Pre_Task", horizontal=True, height=460),
            note="트랙 R은 기존 Pre_Task 산출물을 같은 집계식으로 다시 채점한 결과다(지점 평균). 격자 403개 기준의 우리 결과와 직접 비교하려면 트랙 S 결과를 본다.")
    # ASOS independent check and track S
    rows, rows_s = [], []
    for (var, scale), inf in infos.items():
        g = T.PRIMARY[scale]
        lg = T.GROUPS[scale][g]
        col = f"{VAR_KO[var]}{SCALE_KO[scale][0]} {g}"
        d = load("B", "asos", var, scale)
        if d is not None:
            for m in [x for x in ("M1", inf["prim"]) if x in set(d.method)]:
                for r, ko in (("kma62", "62지점 평균"), ("stations", "지점별")):
                    x = d[(d.method == m) & (d.region == r) & d.lead.isin(lg)].dropna(subset=["crps", "ref_crps"])
                    rows.append({"구분": f"{col} {ko}", "기법": "주 후보" if m == inf["prim"] and m != "M1" else m,
                                 "CRPSS": sk(x, "B")})
        s = load("B", "ts_S", var, scale)
        if s is not None:
            for m in sorted(set(s.method)):
                rows_s.append({"구분": col, "기법": m, "CRPSS": sk(s[(s.method == m) & s.lead.isin(lg)], "B")})
    if rows:
        sec = "③ 관측 독립 점검 (ASOS)"
        B.add(tab, sec, "ov_asos", bar_spec(
            rows, "구분", "CRPSS", card("ASOS 독립 점검 · 실험 B", "ERA5로 학습한 403격자 예측을 학습에 쓰지 않은 ASOS로 채점",
                                      "격자 관측(ERA5)과 지점 관측 모두에서 숙련도 유지 여부", "intermediate"),
            series="기법", highlight="주 후보", height=340),
            note="62지점 평균은 지점 최근접 격자의 멤버를 평균해 KMA62 평균(50지점 이상 보고)과 비교, 지점별은 최근접 격자 멤버를 각 지점과 비교해 "
                 "지점 CRPS를 같은 가중으로 평균한다. 선정에는 쓰지 않는다.")
    if rows_s:
        sec = "③ 관측 독립 점검 (ASOS)"
        B.add(tab, sec, "ov_track_s", heat_spec(
            rows_s, "구분", "기법", "CRPSS", card("트랙 S: 권역평균 보정 · 실험 B", "KMA62 지점 평균 ASOS로 학습·검증",
                                                "Pre_Task와 같은 목표(권역평균)에서의 비교")))
    # experiment C
    pc = paths.RESULTS / "scores"
    cfiles = sorted(pc.glob("expC_*.csv.gz"))
    if cfiles:
        sec = "④ 실험 C (누적 학습)"
        rows = []
        for f in cfiles:
            d = pd.read_csv(f, dtype={"init": str, "target_start": str, "target_end": str})
            var, scale = d["var"].iloc[0], d["scale"].iloc[0]
            grp = T.GROUPS[scale][T.PRIMARY[scale]]
            for lab, x in d[d.lead.isin(grp) & (d.region == "all")].groupby("method"):
                m, cond = lab.split("|")
                rows.append({"조건": f"{m} {cond}", "구분": f"{VAR_KO[var]}{SCALE_KO[scale][0]}", "CRPSS": sk(x, "B")})
        cols = ["기온주", "기온월", "강수주", "강수월"]
        rows.sort(key=lambda r: (r["조건"], cols.index(r["구분"]) if r["구분"] in cols else 9))
        if rows:
            B.add(tab, sec, "ov_c", heat_spec(rows, "구분", "조건", "CRPSS",
                                              card("누적 학습 조건별 CRPSS", "실험 C, 2022–2026",
                                                   "누적이 고정보다 낫다면 운영 중 재학습 가치", "advanced")),
                  note="fix24·cum24·decay는 230회 전체, fix30·cum30은 30년 재예측 체제 12회(2026-05 이후)만이라 "
                       "24계열과 30계열은 서로 직접 비교하지 않는다. decay는 M1 잔차의 지수감쇠 갱신(α=0.05).")


# ---------------------------------------------------------------- one-page summary tables

# key, label, group, direction (hi: larger better, lo: smaller better, zero: closer to 0, one: closer to 1), skill?
TCOLS = [("crpss_a", "CRPSS A", "확률 · 공식 집계", "hi", 1), ("crpss", "CRPSS B", "확률 · 공식 집계", "hi", 1),
         ("crpss_dt", "CRPSS 추세평년", "확률 · 공식 집계", "hi", 1), ("rpss", "RPSS", "확률 · 공식 집계", "hi", 1),
         ("bss_bn", "BSS 이하", "3분위 범주", "hi", 1), ("bss_an", "BSS 이상", "3분위 범주", "hi", 1),
         ("roc_bn", "ROC 이하", "3분위 범주", "hi", 1), ("roc_an", "ROC 이상", "3분위 범주", "hi", 1),
         ("hss", "HSS", "3분위 범주", "hi", 1), ("pc", "적중률", "3분위 범주", "hi", 0),
         ("acc", "ACC", "결정론(앙상블평균)", "hi", 1), ("msss", "MSSS", "결정론(앙상블평균)", "hi", 1),
         ("maess", "MAESS", "결정론(앙상블평균)", "hi", 1), ("mae", "MAE", "결정론(앙상블평균)", "lo", 0),
         ("rmse", "RMSE", "결정론(앙상블평균)", "lo", 0), ("bias", "평균오차", "결정론(앙상블평균)", "zero", 0),
         ("spread_error", "퍼짐/오차", "신뢰도·퍼짐", "one", 0), ("pit_dev", "PIT 이탈", "신뢰도·퍼짐", "lo", 0),
         ("rel", "REL", "신뢰도·퍼짐", "lo", 0), ("res", "RES", "신뢰도·퍼짐", "hi", 0),
         ("mae_sqrt", "√MAE", "강수 전용", "lo", 0), ("pinball90", "P90 핀볼", "강수 전용", "lo", 0),
         ("dry_freq_bias", "무강수 편차", "강수 전용", "zero", 0)]
LEAD_COLS = [c for c in TCOLS if c[0] not in ("crpss_a", "pc", "rel", "res", "pit_dev", "mae_sqrt", "pinball90",
                                              "dry_freq_bias")]


def _vt_vals(s):
    """Flatten a metrics.summarise() dict into table keys."""
    out = {k: s.get(k, np.nan) for k in ("bss_bn", "bss_an", "hss", "pc", "acc", "msss", "maess", "mae", "rmse",
                                          "bias", "spread_error", "pit_dev", "mae_sqrt", "pinball90", "dry_freq_bias")}
    out["roc_bn"], out["roc_an"] = 2 * s["auc_bn"] - 1, 2 * s["auc_an"] - 1
    out["rel"] = (s.get("bs_rel_bn", np.nan) + s.get("bs_rel_an", np.nan)) / 2
    out["res"] = (s.get("bs_res_bn", np.nan) + s.get("bs_res_an", np.nan)) / 2
    return out


def _goodness(v, how):
    return {"hi": v, "lo": -v, "zero": -abs(v), "one": -abs(v - 1)}[how]


def _shade(rows, cols, group_key):
    """Per group and column: rank-based tint 0..1 (1 = best) for each finite value."""
    tint = {}
    for gk in dict.fromkeys(r[group_key] for r in rows):
        rs = [r for r in rows if r[group_key] == gk]
        for k, _, _, how, _ in cols:
            vals = [(i, _goodness(r[k], how)) for i, r in enumerate(rs) if r.get(k) is not None and np.isfinite(r[k])]
            if len(vals) < 2:
                continue
            order = sorted(vals, key=lambda t: t[1])
            for rank, (i, _) in enumerate(order):
                tint[(id(rs[i]), k)] = rank / (len(order) - 1)
    return tint


def _cell(r, k, how, skill, tint, var):
    v = r.get(k)
    if v is None or not np.isfinite(v):
        return "<td class=na>–</td>"
    q = tint.get((id(r), k))
    st = f" style='background:color-mix(in srgb,var(--mark) {round(6 + 44 * q)}%,transparent)'" if q is not None else ""
    cls = " class=best" if q == 1 else (" class=neg" if skill and v < 0 else "")
    dec = 2 if k in ("mae", "rmse", "bias", "mae_sqrt", "pinball90") and var == "prcp" else 3
    return f"<td{cls}{st}>{v:+.{dec}f}</td>" if how in ("hi", "zero") else f"<td{cls}{st}>{v:.{dec}f}</td>"


PRIO = {"운영": 0, "주 후보": 1, "": 2, "기준": 3}


def method_rows(infos, sel):
    """One row per product x method with every summary measure (main lead group)."""
    rows = []
    for (var, scale), inf in infos.items():
        vt, a, b = inf.get("vt"), inf.get("a"), inf.get("b")
        if vt is None or b is None:
            continue
        grp = T.GROUPS[scale][T.PRIMARY[scale]]
        pk = f"{var}_{scale}"
        op = (sel.get(pk) or {}).get("method", "M1")
        cnd = inf["prim"]
        bb = b[(b.region == "all") & b.lead.isin(grp)]
        aa = a[(a.region == "all") & a.lead.isin(grp)] if a is not None else None
        for m in vt["labels"]:
            r = {"p": pk, "var": var, "상품": f"{VAR_KO[var]} {SCALE_KO[scale]} {T.PRIMARY[scale]}", "기법": m,
                 "설정": vt["specs"][m],
                 "역할": "운영" if m == op else ("주 후보" if m == cnd else ("기준" if m == "M0" else "")),
                 "crpss_a": sk(aa[aa.method == m], "A") if aa is not None else np.nan,
                 "crpss": sk(bb[bb.method == m], "B"), "crpss_dt": sk(bb[bb.method == m], "B", ref="ref_dt"),
                 "rpss": sk(bb[bb.method == m], "B", "rps", "ref_rps")}
            r.update(_vt_vals(vt["summ"][m]))
            rows.append(r)
    pord = [k for k, _ in PRODUCTS]
    rows.sort(key=lambda r: (pord.index(r["p"]), PRIO[r["역할"]], -np.nan_to_num(r["crpss"], nan=-9)))
    return rows


def build_tables(B, rows, infos, sel):
    sec = "종합표"
    if not rows:
        return
    prio = PRIO
    tint = _shade(rows, TCOLS, "p")
    groups = list(dict.fromkeys(c[2] for c in TCOLS))
    h1 = "<th rowspan=2>기법</th><th rowspan=2>역할</th>" + "".join(
        f"<th colspan={sum(c[2] == g for c in TCOLS)} class=grp>{g}</th>" for g in groups)
    h2 = "".join(f"<th>{lab}</th>" for _, lab, _, _, _ in TCOLS)
    body, last = [], None
    for r in rows:
        if r["p"] != last:
            body.append(f"<tr class=gh data-p='{r['p']}'><td colspan={len(TCOLS) + 2}>{html.escape(r['상품'])}</td></tr>")
            last = r["p"]
        role = f"<span class='role r{prio[r['역할']]}'>{r['역할']}</span>" if r["역할"] else ""
        body.append(f"<tr data-p='{r['p']}'{' class=op' if r['역할'] == '운영' else ''}>"
                    f"<td title='{html.escape(r['설정'])}'>{html.escape(r['기법'])}</td><td>{role}</td>"
                    + "".join(_cell(r, k, how, s, tint, r["var"]) for k, _, _, how, s in TCOLS) + "</tr>")
    tbl = (f"<div class='tbl big'><table><thead><tr>{h1}</tr><tr>{h2}</tr></thead><tbody>{''.join(body)}"
           f"</tbody></table></div>")
    csv_cols = ["상품", "기법", "설정", "역할"] + [k for k, *_ in TCOLS]
    pd.DataFrame(rows)[csv_cols].rename(columns={k: lab for k, lab, *_ in TCOLS}).to_csv(
        OUT / "summary_methods.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    B.add_block("종합", sec, "전체 결과 종합표: 상품 × 기법 × 지표",
                "목표 리드(1개월 전망 W03–06, 3개월 전망 M01–03). A는 재예측 교차검증 1993–2016, 나머지는 실험 B 2022–2026 실예측 230회",
                tbl + LEGEND_TBL + "<p class=note><a href='summary_methods.csv' download data-dl>CSV 내려받기</a><span class=dlmsg></span> · "
                "기법 이름에 마우스를 올리면 설정이 보인다. 상품 버튼으로 해당 상품만 걸러 볼 수 있다.</p>",
                _methods_take(rows))

    # operational method by lead
    lrows = []
    for (var, scale), inf in infos.items():
        vt, b = inf.get("vt"), inf.get("b")
        if vt is None or b is None:
            continue
        pk = f"{var}_{scale}"
        op = (sel.get(pk) or {}).get("method", "M1")
        if op not in vt["by_lead"]:
            continue
        for l in vt["leads"]:
            x = b[(b.region == "all") & (b.lead == l) & (b.method == op)]
            r = {"p": pk, "var": var, "상품": f"{VAR_KO[var]} {SCALE_KO[scale]}", "기법": op, "리드": l,
                 "crpss": sk(x, "B"), "crpss_dt": sk(x, "B", ref="ref_dt"), "rpss": sk(x, "B", "rps", "ref_rps")}
            r.update(_vt_vals(vt["by_lead"][op][l]))
            lrows.append(r)
    tint = _shade(lrows, LEAD_COLS, "p")
    groups = list(dict.fromkeys(c[2] for c in LEAD_COLS))
    h1 = "<th rowspan=2>리드</th>" + "".join(
        f"<th colspan={sum(c[2] == g for c in LEAD_COLS)} class=grp>{g}</th>" for g in groups)
    h2 = "".join(f"<th>{lab}</th>" for _, lab, _, _, _ in LEAD_COLS)
    body, last = [], None
    for r in lrows:
        if r["p"] != last:
            body.append(f"<tr class=gh data-p='{r['p']}'><td colspan={len(LEAD_COLS) + 1}>"
                        f"{html.escape(r['상품'])} · 운영 {html.escape(r['기법'])}</td></tr>")
            last = r["p"]
        role = LEAD_ROLE.get(r["리드"], "")
        body.append(f"<tr data-p='{r['p']}'{' class=tgt' if role == '목표' else ''}><td>{r['리드']} "
                    f"<span class='lr {role}'>{role}</span></td>"
                    + "".join(_cell(r, k, how, s, tint, r["var"]) for k, _, _, how, s in LEAD_COLS) + "</tr>")
    tbl = (f"<div class='tbl big'><table><thead><tr>{h1}</tr><tr>{h2}</tr></thead><tbody>{''.join(body)}"
           f"</tbody></table></div>")
    for r in lrows:
        r["구분"] = LEAD_ROLE.get(r["리드"], "")
    lc = ["상품", "기법", "리드", "구분"] + [k for k, *_ in LEAD_COLS]
    pd.DataFrame(lrows)[lc].rename(columns={k: lab for k, lab, *_ in LEAD_COLS}).to_csv(
        OUT / "summary_leads.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    B.add_block("종합", sec, "운영 기법 리드별 종합표",
                "상품별 운영 기법, 실험 B 2022–2026. 색은 상품 안에서 리드끼리 비교한 순위. " + TARGET_NOTE,
                tbl + "<p class=note><a href='summary_leads.csv' download data-dl>CSV 내려받기</a><span class=dlmsg></span></p>",
                _leads_take(lrows))


def _methods_take(rows):
    r = next((r for r in rows if r["p"] == "t15m_mon" and r["역할"] == "운영"), None)
    if r is None or not np.isfinite(r["crpss_dt"]):
        return None
    return (f"기온 월별 운영 {r['기법']} CRPSS {r['crpss']:.3f} 중 추세를 반영한 평년 기준으로도 {r['crpss_dt']:.3f}가 남는다. "
            "강수는 모든 기법이 평년 근처")


def _groups_take(rows):
    v = lambda k: next((r["CRPSS"] for r in rows if r["구분"] == k and r["기법"] == "M1"), np.nan)
    p = [v("강수 W03–06 목표"), v("강수 M01–03 목표")]
    return (f"M1 기준 기온 목표 W03–06 {v('기온 W03–06 목표'):.2f}, M01–03 {v('기온 M01–03 목표'):.2f}. "
            f"강수 목표 리드는 {np.nanmin(p):+.3f}–{np.nanmax(p):+.3f}로 평년 수준")


def _leads_take(lrows):
    t = lambda p: [r["crpss"] for r in lrows if r["p"] == p and LEAD_ROLE.get(r["리드"]) == "목표"] or [np.nan]
    tw, tm, pw = t("t15m_week"), t("t15m_mon"), t("prcp_week")
    return (f"목표 리드 운영 CRPSS: 기온 1개월 W03–06 {min(tw):.2f}–{max(tw):.2f}, 3개월 M01–03 {min(tm):.2f}–{max(tm):.2f}. "
            f"강수 1개월 W03–06은 {min(pw):+.3f}–{max(pw):+.3f}로 평년 수준")


LEGEND_TBL = ("<p class=note>색이 진할수록 같은 상품 안에서 순위가 높다(굵은 글씨가 1위). 기술점수(CRPSS·RPSS·BSS·ROC·HSS·ACC·MSSS·MAESS)는 "
              "0이 평년 수준이고 음수는 <span class=neg>붉은 글씨</span>. MAE·RMSE·평균오차 단위는 기온 °C, 강수 mm. "
              "평균오차·무강수 편차는 0, 퍼짐/오차는 1에 가까울수록 좋다. REL·RES는 BN·AN 브라이어 점수 분해의 평균"
              "(REL 작을수록, RES 클수록 좋음). ROC는 2×AUC−1.</p>")


PRODUCTS = [("all", "전체"), ("t15m_week", "기온 1개월(주별)"), ("t15m_mon", "기온 3개월(월별)"),
            ("prcp_week", "강수 1개월(주별)"), ("prcp_mon", "강수 3개월(월별)")]
DIMS = [("summary", "1. 종합 비교 · 기법 정의"), ("lead", "2. 리드 타임별 성능"), ("season", "3. 계절별 · 달력월별 성능"),
        ("year", "4. 연도별 성능"), ("metric", "5. 검증방법별 · 종합표"), ("space", "6. 지도 · 신뢰도 · PIT")]
SEC2DIM = {"① 리드타임별 성능": "lead", "② 계절별 성능": "season", "③ 연도별 성능": "year",
           "④ 검증방법별 성능": "metric", "⑤ 남북·유의성": "metric", "⑥ 공간 분포": "space",
           "⑦ 공간 일관성 (§5.4)": "space", "⑧ 경로 G1 대 G2 (탐색)": "metric", "⓪ 종합 비교": "summary",
           "① 기법 × 변수 스코어카드": "summary", "② 리드 그룹별 비교": "lead", "③ 기존 방식(Pre_Task) 비교": "metric",
           "③ 관측 독립 점검 (ASOS)": "metric", "④ 실험 C (누적 학습)": "metric", "종합표": "metric"}
NAME2DIM = (("_rel_an", "space"), ("_rel_bn", "space"), ("_pit", "space"), ("_spread", "space"))

DIM_NOTE = {
    "summary": "상품과 지표를 바꿔 가며 전 기법의 순위와 기법 × 상품 성적을 비교하고, 아래 사전에서 각 기법의 수식과 이 연구에서의 역할을 확인한다.",
    "lead": "1개월 전망 목표는 W03–W06(음영), 3개월 전망 목표는 M01–M03이다. W01–W02는 참고, W07–W08은 확장 리드다. 리드가 길어질수록 숙련도가 어떻게 줄어드는지. 상품별 리드 × 기법 표와 실험 B(2022–2026 실예측)·실험 A(1993–2016 재예측) 곡선을 함께 본다.",
    "season": "목표 기간이 시작하는 달로 계절과 달력월을 나눴다. 공식 집계식은 그 계절(달)에 있는 사례만 같은 가중으로 평균한다.",
    "year": "목표연도별(B), 시험연도별(A), 2017–2021 블라인드(A-T). A-T에는 관측 추세를 연장한 기후값을 함께 그렸다.",
    "metric": "상품 × 기법 × 23개 지표 종합표, 검증지표 히트맵, 남북·유의성, ASOS 독립 점검, Pre_Task 재현, 누적 학습(실험 C), 경로 G2.",
    "space": "격자별 지도(실제 해안선·시도 경계), 신뢰도 곡선, PIT, 퍼짐/오차, 공간 일관성.",
}

FAM = {  # code: (name, class, formula)
    "M0": ("RAW (원시 예측)", "기준선", "보정 없음. GloSea6 원격자를 ERA5 0.25° 403격자로 쌍선형 보간만 한다"),
    "M1": ("평균편차 보정 (Mean Bias)", "모수 · 단순",
           "기온 x̂ = x + (ȳ_obs − x̄_hcst) [가산] / 강수 x̂ = x · ȳ_obs / x̄_hcst [승산]"),
    "M2": ("평균·분산 보정 (MVA)", "모수 · 분산", "x̂ = ȳ + (x − x̄) · s_y / s_x, 강수는 √ 공간에서 적용 후 역변환(비음수)"),
    "M3": ("경험적 분위사상 (EQM)", "비모수 · 분위사상",
           "x̂ = F_obs⁻¹(F_hcst(x)), 학습 범위 밖은 끝값 차이(기온)·비율(강수) 외삽, 건조빈도는 사상으로 보정"),
    "M4": ("모수 분위사상 (정규 / 베르누이-감마)", "모수 · 분위사상",
           "기온 정규 QM(M2와 동치) / 강수 무강수 확률 + 양수 감마 분포 QM"),
    "M5": ("Pre_Task식 DQM / QM", "기존 방식 재정의",
           "기온 선형추세 제거 → 정규 DQM → 목표연도 관측추세 복원 / 강수 경험 QM (연도축·누설 통일)"),
    "M6": ("분위 델타 사상 (QDM, Cannon et al. 2015)", "분위 델타 · 분포형",
           "Q(p) = Q_obs(p) + Q_f(p) − Q_hcst(p), 강수는 비율. Q_f는 당회 발행 멤버의 경험분포"),
    "M7": ("앙상블평균 회귀 (CCR)", "회귀 · 분포형",
           "N(ȳ + ρ · s_y · (x̄_f − x̄_h) / s_x̄, s_y √((1 − ρ²)(1 + 1/n))), 강수는 정규점수 공간, ECC로 멤버 복원"),
    "M8": ("EMOS / NGR (CRPS 최소화)", "CRPS 분포회귀",
           "기온 N(a + b · z, e^c) / 강수 0-검열 √-정규, CRPS 직접 최소화 후 ECC로 멤버 복원"),
    "M10": ("분위 평균 결합", "결합", "Q(p) = w · Q_a(p) + (1 − w) · Q_b(p), w는 학습 표본 안의 한 해 빼기로 리드별 학습"),
}
SHORT = {"M0": "RAW", "M1": "평균편차", "M2": "MVA", "M3": "EQM", "M4": "모수QM", "M5": "Pre_Task식", "M6": "QDM",
         "M7": "회귀", "M8": "EMOS", "M10": "결합"}
OPT_NOTE = ("조합 표기: <b>_infl</b> 재예측 멤버 퍼짐 복원(기온) · <b>w</b> 이전 52주 발행으로 계수 학습 · <b>_sn</b> 남·북한별 계수 공유 · "
            "<b>_k1·_k2</b> 인접 발행 ±1·2주를 함께 학습 · <b>_dq</b> 원격자 강수 역양자화. 설정 원문은 종합표의 기법 이름에 마우스를 올리면 보인다.")
RANK_METS = [("crpss", "실험 B CRPSS"), ("rpss", "실험 B RPSS"), ("crpss_a", "실험 A CRPSS"), ("acc", "실험 B ACC")]
HEAT_METS = [("crpss", "B CRPSS"), ("rpss", "B RPSS"), ("crpss_a", "A CRPSS"), ("crpss_dt", "B 추세평년"),
             ("bss_bn", "B BSS 이하"), ("bss_an", "B BSS 이상"), ("acc", "B ACC"), ("hss", "B HSS")]
PLAB = {"t15m_week": "기온 · 1개월 전망 (주별 W03–W06)", "t15m_mon": "기온 · 3개월 전망 (월별 M01–M03)",
        "prcp_week": "강수 · 1개월 전망 (주별 W03–W06)", "prcp_mon": "강수 · 3개월 전망 (월별 M01–M03)"}
PKEYS = [k for k, _ in PRODUCTS[1:]]


def fam(m):
    import re
    return re.match(r"M\d+", m).group(0)


def f3(v, d=3, sign=True):
    if v is None or not np.isfinite(v):
        return "–"
    return (f"{v:+.{d}f}" if sign else f"{v:.{d}f}").replace("-", "−")


def tint(v, vmax):
    """Diverging cell background: teal above 0, red below, neutral at 0 (value is always printed)."""
    if v is None or not np.isfinite(v) or not vmax:
        return ""
    a = min(abs(v) / vmax, 1)
    c = (14, 124, 134) if v >= 0 else (200, 64, 64)
    return f" style='background:rgba({c[0]},{c[1]},{c[2]},{0.06 + 0.40 * a:.2f})'"


def stage2_verdicts():
    p = paths.REPORTS / "stage2.md"
    out, key = {}, None
    if not p.exists():
        return out
    lab2key = {f"{VAR_KO[v]} {SCALE_KO[s]}": f"{v}_{s}" for v in VAR_KO for s in SCALE_KO}
    for line in p.read_text().splitlines():
        if line.startswith("## "):
            key = lab2key.get(line[3:].strip())
        elif key and line.startswith("| 우월"):
            out.setdefault(key, {})["sup"] = line.split("|")[2].strip()
        elif key and line.startswith("판정:"):
            out.setdefault(key, {})["verdict"] = line.split("**")[1] if "**" in line else line[3:].strip()
    return out


def op_stats(infos, rows, sel):
    """Per product: operational method, its scores by lead / season / year / region and the ASOS check."""
    out = {}
    for (var, scale), inf in infos.items():
        pk = f"{var}_{scale}"
        b = inf.get("b")
        rs = [r for r in rows if r["p"] == pk]
        if b is None or not rs:
            continue
        op = (sel.get(pk) or {}).get("method", "M1")
        grp = T.GROUPS[scale][T.PRIMARY[scale]]
        g = lambda m: next((r for r in rs if r["기법"] == m), {})
        bo = b[b.method == op]
        bm0 = b[b.method == "M0"]
        cand = [r for r in rs if r["기법"] != "M0" and np.isfinite(r["crpss"])]
        cand_a = [r for r in rs if r["기법"] != "M0" and np.isfinite(r["crpss_a"])]
        s = {"op": op, "prim": inf["prim"], "row": g(op), "m0": g("M0"), "m1": g("M1"), "cand_row": g(inf["prim"]),
             "best_b": max(cand, key=lambda r: r["crpss"]) if cand else {},
             "best_a": max(cand_a, key=lambda r: r["crpss_a"]) if cand_a else {}, "rs": rs,
             "lead": {l: sk(bo[(bo.region == "all") & (bo.lead == l)], "B") for l in sorted(b.lead.unique())},
             "season": {}, "year": {}, "season0": {}, "year0": {}}
        x, x0 = bo[(bo.region == "all") & bo.lead.isin(grp)], bm0[(bm0.region == "all") & bm0.lead.isin(grp)]
        for k in SEASONS:
            s["season"][k], s["season0"][k] = sk(x[x.season == k], "B"), sk(x0[x0.season == k], "B")
        for y in sorted(x.tyear.unique()):
            s["year"][y], s["year0"][y] = sk(x[x.tyear == y], "B"), sk(x0[x0.tyear == y], "B")
        for r in ("south", "north"):
            s[r] = sk(bo[(bo.region == r) & bo.lead.isin(grp)], "B")
        d = load("B", "asos", var, scale)
        s["asos"] = np.nan
        if d is not None and op in set(d.method):
            y = d[(d.method == op) & (d.region == "kma62") & d.lead.isin(grp)].dropna(subset=["crps", "ref_crps"])
            s["asos"] = sk(y, "B")
        out[pk] = s
    return out


# ---------------------------------------------------------------- summary panels (tab 1)

def build_rank(B, rows, sel):
    for pk in PKEYS:
        rs = [r for r in rows if r["p"] == pk]
        op = (sel.get(pk) or {}).get("method", "M1")
        for k, lab in RANK_METS:
            x = sorted([r for r in rs if np.isfinite(r[k])], key=lambda r: -r[k])
            if not x:
                continue
            name = lambda r: f"{r['기법']} {SHORT[fam(r['기법'])]}"
            data = [{"기법": name(r), lab: round(r[k], 4)} for r in x]
            hl = next((name(r) for r in x if r["기법"] == op), None)
            rank = next((i + 1 for i, r in enumerate(x) if r["기법"] == op), None)
            take = (f"운영 {op} {rank}위 / {len(x)}개, 1위 {x[0]['기법']} {f3(x[0][k])}" if rank
                    else f"1위 {x[0]['기법']} {f3(x[0][k])}")
            B.add_spec(f"rank_{pk}_{k}", bar_spec(
                data, "기법", lab, card(f"{PLAB[pk]} · {lab}", "목표 리드, 운영 기법 강조", take, "basic"),
                highlight=hl, horizontal=True, height=max(260, 22 * len(x) + 70)))


def rank_panel_html(rows, sel):
    first = PKEYS[0]
    st = json.dumps({"prod": first, "met": "crpss"})
    pb = "".join(f"<button type=button class=tgp data-k=prod data-v={pk}>{dict(PRODUCTS)[pk]}</button>" for pk in PKEYS)
    mb = "".join(f"<button type=button class=tgm data-k=met data-v={k}>{lab}</button>" for k, lab in RANK_METS)
    figs = []
    for pk in PKEYS:
        for k, lab in RANK_METS:
            n = f"rank_{pk}_{k}"
            figs.append(f"<figure data-show='{pk}|{k}' hidden><img src='charts/{n}.png' alt='{PLAB[pk]} {lab} 기법 순위' "
                        f"loading=lazy><figcaption>{{take:{n}}}</figcaption></figure>")
    return (f"<article class='fig panel' data-p=all data-d=summary data-key=0 data-panel data-keys='prod,met' "
            f"data-state='{st}'><div class=ph><h3>전 기법 성능 순위</h3><span class=hint>목표 리드(W03–06 · M01–03) · 운영 기법 강조</span></div>"
            f"<div class=tg>{pb}</div><div class=tg>{mb}</div>{''.join(figs)}</article>")


def heat_panel_html(rows, sel):
    methods = sorted({r["기법"] for r in rows}, key=lambda m: (int(fam(m)[1:]), m))
    val = {(r["p"], r["기법"]): r for r in rows}
    ops = {pk: (sel.get(pk) or {}).get("method", "M1") for pk in PKEYS}
    tables = []
    for k, lab in HEAT_METS:
        vmax = {pk: np.nanmax([abs(r[k]) for r in rows if r["p"] == pk and np.isfinite(r[k])] or [np.nan])
                for pk in PKEYS}
        body = []
        for m in methods:
            tds = []
            for pk in PKEYS:
                r = val.get((pk, m))
                v = r[k] if r else None
                if v is None or not np.isfinite(v):
                    tds.append("<td class=na>–</td>")
                    continue
                extra = f"<small>A {f3(r['crpss_a'])}</small>" if k == "crpss" and np.isfinite(r["crpss_a"]) else ""
                cls = " class=opc" if ops[pk] == m else ""
                tds.append(f"<td{cls}{tint(v, vmax[pk])}>{f3(v, 4 if k == 'crpss' else 3)}{extra}</td>")
            hl = " class=op" if m in ops.values() else ""
            body.append(f"<tr{hl}><td>{m} · {SHORT[fam(m)]}</td>{''.join(tds)}</tr>")
        head = "<th>기법</th>" + "".join(f"<th>{dict(PRODUCTS)[pk]}</th>" for pk in PKEYS)
        tables.append(f"<div data-show='{k}' hidden class='tbl hm'><table><thead><tr>{head}</tr></thead>"
                      f"<tbody>{''.join(body)}</tbody></table></div>")
    mb = "".join(f"<button type=button class=tgm data-k=met data-v={k}>{lab}</button>" for k, lab in HEAT_METS)
    st = json.dumps({"met": "crpss"})
    return (f"<article class='fig panel' data-p=all data-d=summary data-key=0 data-panel data-keys=met data-state='{st}'>"
            f"<div class=ph><h3>{len(methods)}개 기법 × 4개 대상 히트맵</h3><span class=hint>테두리 칸이 운영 기법</span></div>"
            f"<div class=tg>{mb}</div>{''.join(tables)}"
            "<p class=note>청록은 평년보다 나음, 붉은색은 평년보다 나쁨(색 농도는 상품 안 최대 절댓값 기준). "
            "B CRPSS 칸의 작은 글씨는 실험 A(1993–2016 재예측) 값. 빈칸은 그 변수에 적용하지 않는 조합.</p></article>")


def dict_html(rows, infos, sel):
    trs = []
    for f, (name, cls, formula) in FAM.items():
        rs = [r for r in rows if fam(r["기법"]) == f]
        if not rs:
            continue
        variants = ", ".join(dict.fromkeys(r["기법"] for r in rs))
        role = []
        ops = [dict(PRODUCTS)[r["p"]] for r in rs if r["역할"] == "운영"]
        cands = [f"{dict(PRODUCTS)[r['p']]}({r['기법']})" for r in rs if r["역할"] == "주 후보"]
        bests = []
        for pk in PKEYS:
            x = [r for r in rows if r["p"] == pk and r["기법"] != "M0" and np.isfinite(r["crpss"])]
            if x:
                t = max(x, key=lambda r: r["crpss"])
                if fam(t["기법"]) == f:
                    bests.append(f"{dict(PRODUCTS)[pk]}({t['기법']} {f3(t['crpss'])})")
        if ops:
            role.append(f"<b>운영 채택</b>: {', '.join(ops)}")
        if cands:
            role.append(f"Stage 1b 주 후보: {', '.join(cands)}")
        if bests:
            role.append(f"실험 B 최고: {', '.join(bests)}")
        if f == "M0":
            role.append("편향보정 전 원모델 성능 기준선")
        hl = " class=op" if ops else ""
        trs.append(f"<tr{hl}><td><b>{f}</b></td><td><b>{html.escape(name)}</b><small>{html.escape(variants)}</small></td>"
                   f"<td><span class=cat>{cls}</span></td><td class=fx>{html.escape(formula)}</td>"
                   f"<td>{' · '.join(role) or '탐색 비교'}</td></tr>")
    return ("<article class='fig wide panel' data-p=all data-d=summary data-key=0><div class=ph>"
            f"<h3>적용한 편향보정 기법 {len(trs)}종 정의 사전</h3><span class=hint>역할은 실험 결과에서 자동 산출</span></div>"
            "<div class='tbl dict'><table><thead><tr><th>코드</th><th>기법명 · 조합</th><th>분류</th><th>수식 및 핵심 원리</th>"
            f"<th>이 연구에서의 역할</th></tr></thead><tbody>{''.join(trs)}</tbody></table></div>"
            f"<p class=note>{OPT_NOTE}</p></article>")


def build_lead_tables(B, infos, rows, sel):
    for (var, scale), inf in infos.items():
        b, pk = inf.get("b"), f"{var}_{scale}"
        if b is None:
            continue
        op = (sel.get(pk) or {}).get("method", "M1")
        ms = [r["기법"] for r in rows if r["p"] == pk] or sorted(set(b.method))
        x = by(b[b.region == "all"], "B", "lead", ms)
        leads = sorted(x.lead.unique())
        cell = {(r.method, r.lead): r.value for r in x.itertuples()}
        vmax = np.nanmax(np.abs(x.value.to_numpy())) if len(x) else 1
        tgt = {r["기법"]: r["crpss"] for r in rows if r["p"] == pk}   # official aggregate over the target leads
        body = []
        for m in ms:
            vals = [cell.get((m, l), np.nan) for l in leads]
            tv = tgt.get(m, np.nan)
            tds = "".join(f"<td{tint(v, vmax)}>{f3(v)}</td>" for v in vals)
            body.append(f"<tr{' class=op' if m == op else ''}><td>{m} · {SHORT[fam(m)]}</td>{tds}"
                        f"<td class=tm{tint(tv, vmax)}><b>{f3(tv)}</b></td></tr>")
        gname = T.PRIMARY[scale]
        head = ("<th>기법</th>" + "".join(f"<th class='{'ltg' if LEAD_ROLE.get(l) == '목표' else 'lrf'}'>{l}"
                                         f"<small>{LEAD_ROLE.get(l, '')}</small></th>" for l in leads)
                + f"<th class=tm>목표 평균<small>{GROUP_KO[gname].split()[0]}</small></th>")
        tab = f"{VAR_KO[var]} {SCALE_KO[scale]}"
        o = [cell.get((op, l), np.nan) for l in leads]
        ref = [v for l, v in zip(leads, o) if LEAD_ROLE.get(l) == "참고"]
        take = (f"운영 {op}: 목표 {GROUP_KO[gname].split()[0]} 평균 {f3(tgt.get(op, np.nan))}"
                + (f", 참고 W01–02는 {f3(min(ref))}–{f3(max(ref))}" if ref else "")) if leads else None
        B.add_block(tab, "① 리드타임별 성능", "리드 타임 × 기법 CRPSS 표",
                    f"{tab}, 실험 B 2022–2026 실예측, 굵은 행이 운영 기법. {TARGET_KO[scale]}",
                    f"<div class='tbl hm'><table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>",
                    take, first=True)


# ---------------------------------------------------------------- header, KPI cards, callout

def kpi_html(ops, s2):
    out = []
    for pk in PKEYS:
        s = ops.get(pk)
        if not s:
            continue
        r, m0, c, bb = s["row"], s["m0"], s["cand_row"], s["best_b"]
        v = s2.get(pk, {}).get("verdict", "판정 전")
        ok = v.startswith("채택")
        cand = (f"<b>Stage 1b 주 후보</b>: {s['prim']} ({f3(c.get('crpss', np.nan))}) · "
                f"<span class='vd {'ok' if ok else 'no'}'>{'채택' if ok else '불채택'}</span>")
        out.append(f"<div class='kpi {pk[:4]}'><div class=lab>{PLAB[pk]}</div>"
                   f"<div class=num>{f3(r.get('crpss', np.nan), 4)}<span class=chip>운영: {s['op']}</span></div>"
                   f"<div class=ln><b>RAW→운영</b>: {f3(m0.get('crpss', np.nan))} → <b>{f3(r.get('crpss', np.nan))}</b> "
                   f"(RPSS {f3(r.get('rpss', np.nan))})</div><div class=ln>{cand}</div>"
                   f"<div class=ln><b>실험 B 1위</b>: {bb.get('기법', '–')} ({f3(bb.get('crpss', np.nan))}) · "
                   f"추세평년 {f3(r.get('crpss_dt', np.nan))}</div></div>")
    return "<div class=kpis>" + "".join(out) + "</div>"


def callout_html(ops, s2):
    if not ops:
        return ""
    sel_txt = " · ".join(f"{dict(PRODUCTS)[pk]} <b>{ops[pk]['op']}</b>"
                         + (" (주 후보 채택)" if s2.get(pk, {}).get("verdict", "").startswith("채택") else "")
                         for pk in PKEYS if pk in ops)
    tm = ops.get("t15m_mon", {}).get("row", {})
    pr = [ops[pk]["row"].get("crpss", np.nan) for pk in ("prcp_week", "prcp_mon") if pk in ops]
    se = [ops[pk]["row"].get("spread_error", np.nan) for pk in ("prcp_week", "prcp_mon") if pk in ops]
    return (f"<div class=callout><b class=hd>▶ Stage 2 판정 (사전 등록 규칙, 실험 B 230회)</b>: {sel_txt}. "
            "기온의 분산·분위 보정 후보는 M1보다 유의하게 낫지 않아 단순한 M1을 유지했다. "
            f"기온 월별 운영 CRPSS <b class=em>{f3(tm.get('crpss', np.nan))}</b> 중 추세를 반영한 평년 기준으로도 "
            f"<b class=em>{f3(tm.get('crpss_dt', np.nan))}</b>가 남는다. 강수는 운영 CRPSS {f3(min(pr))}~{f3(max(pr))}로 "
            f"평년 수준이고 앙상블 퍼짐이 실제 오차의 {min(se):.2f}–{max(se):.2f}배다. "
            "각 탭에서 리드·계절·연도·지표별 성능을 직접 비교할 수 있다.</div>")


# ---------------------------------------------------------------- one-page summary

ONE_CSS = """
*{box-sizing:border-box}body{margin:0;background:#eef2f6;color:#1d2733;font:12.5px/1.45 "Pretendard","Noto Sans KR",system-ui,sans-serif}
.page{max-width:1480px;margin:14px auto;background:#fff;border-radius:12px;box-shadow:0 2px 10px rgba(20,40,70,.08);padding:0 0 14px}
.hdr{background:linear-gradient(110deg,#13294b,#0f5c6e);color:#fff;padding:14px 18px;border-radius:12px 12px 0 0;display:flex;justify-content:space-between;gap:12px;align-items:center}
.hdr h1{font-size:18px;margin:0 0 3px}.hdr p{margin:0;font-size:12px;opacity:.85}
.btns{display:flex;gap:8px}.btns a,.btns button{font:inherit;font-size:12px;font-weight:700;color:#fff;background:rgba(255,255,255,.16);border:1px solid rgba(255,255,255,.35);border-radius:6px;padding:6px 11px;cursor:pointer;text-decoration:none;white-space:nowrap}
section{padding:10px 16px 0}h2{font-size:13.5px;margin:4px 0 6px;padding-left:8px;border-left:4px solid #13294b;display:flex;justify-content:space-between}
h2 span{font-weight:400;color:#5b6876;font-size:11.5px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th{background:#f3f6fa;color:#33414f;font-weight:700;font-size:11.5px;padding:5px 6px;border:1px solid #e1e7ee;text-align:center}
td{padding:4px 6px;border:1px solid #e9eef3;text-align:center;font-size:12px}
td:first-child{text-align:left;font-weight:700;white-space:nowrap}
td small{display:block;color:#5b6876;font-size:10.5px;font-weight:400}
tr.op td{background:#eef4fb}tr.op td:first-child{box-shadow:inset 3px 0 #13294b}
.chip{display:inline-block;background:#13294b;color:#fff;border-radius:4px;padding:1px 6px;font-size:11px;font-weight:700}
.fail{display:inline-block;background:#fde7e7;color:#b3261e;border-radius:4px;padding:1px 6px;font-size:11px;font-weight:700}
.pass{display:inline-block;background:#e2f3ef;color:#0b6b5f;border-radius:4px;padding:1px 6px;font-size:11px;font-weight:700}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:0 6px}.cols3{display:grid;grid-template-columns:1fr 1fr;gap:0 6px}
.na{color:#9aa5b1}.av{color:#4a5663;font-size:11px}
.foot{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:12px 16px 0}
.foot div{border-left:4px solid #0f8a7e;background:#f4faf8;padding:8px 10px;font-size:12px;border-radius:4px}
.legend{color:#5b6876;font-size:11px;margin:4px 0 0}
@media print{@page{size:A4 landscape;margin:7mm}body{background:#fff;font-size:10px}.page{box-shadow:none;margin:0;max-width:none}.btns{display:none}
td,th{padding:2px 4px;font-size:9.5px}*{-webkit-print-color-adjust:exact;print-color-adjust:exact}}
@media(max-width:900px){.cols,.cols3,.foot{grid-template-columns:1fr}}
"""


def onepage_html(rows, ops, s2, sha):
    pn = dict(PRODUCTS)
    # ① product summary
    trs = []
    for pk in PKEYS:
        s = ops.get(pk)
        if not s:
            continue
        r, m0, m1 = s["row"], s["m0"], s["m1"]
        ba, bb = s["best_a"], s["best_b"]
        unit = "°C" if pk.startswith("t15m") else "mm"
        d = 2 if unit == "°C" else 1
        v = s2.get(pk, {})
        ok = v.get("verdict", "").startswith("채택")
        trs.append(
            f"<tr class=op><td>{PLAB[pk]}</td><td><span class=chip>{s['op']}</span><small>주 후보: {s['prim']}</small></td>"
            f"<td>{f3(m0.get('crpss_a', np.nan))} → <b>{f3(m1.get('crpss_a', np.nan))}</b><small>최고 {ba.get('기법', '–')} "
            f"{f3(ba.get('crpss_a', np.nan))}</small></td>"
            f"<td{tint(r['crpss'], 0.35)}>{f3(m0.get('crpss', np.nan))} → <b>{f3(r['crpss'], 4)}</b>"
            f"<small>개선 {f3(r['crpss'] - m0.get('crpss', np.nan))}</small></td>"
            f"<td><b>{f3(r['crpss_dt'])}</b> / {f3(r['rpss'])}</td><td>{f3(r['bss_bn'])} / {f3(r['bss_an'])}</td>"
            f"<td>{f3(r['hss'])} / <b>{f3(r['acc'])}</b></td>"
            f"<td>{f3(r['bias'], d)}{unit} · {f3(r['mae'], d, False)}<small>RMSE {f3(r['rmse'], d, False)} · 퍼짐비 "
            f"{f3(r['spread_error'], 2, False)}</small></td><td>{f3(r['msss'])} / {f3(r['maess'])}</td>"
            f"<td>남 {f3(s['south'])} / 북 {f3(s['north'])}<small>ASOS 62지점 {f3(s['asos'])}</small></td>"
            f"<td><span class={'pass' if ok else 'fail'}>{'채택' if ok else '불채택'}</span> → {s['op']}"
            f"<small>우월 {html.escape(v.get('sup', '–'))}</small></td>"
            f"<td><b>{bb.get('기법', '–')}</b><small>{f3(bb.get('crpss', np.nan))}</small></td></tr>")
    t1 = ("<table><thead><tr><th>대상 (목표 리드)</th><th>운영 채택 /<br>Stage 1b 주 후보</th><th>실험 A CRPSS<br>RAW→M1 / 최고</th>"
          "<th>실험 B CRPSS<br>RAW→운영 (개선)</th><th>추세평년 CRPSS<br>/ RPSS</th><th>BSS<br>이하 / 이상</th>"
          "<th>HSS / ACC</th><th>평균오차 · MAE<br>RMSE · 퍼짐비</th><th>MSSS / MAESS</th><th>남북 CRPSS<br>ASOS 독립 검증</th>"
          f"<th>Stage 2 판정<br>(후보 → 운영)</th><th>실험 B 1위</th></tr></thead><tbody>{''.join(trs)}</tbody></table>")
    # ② all methods
    methods = sorted({r["기법"] for r in rows}, key=lambda m: (int(fam(m)[1:]), m))
    val = {(r["p"], r["기법"]): r for r in rows}
    vmax = {pk: np.nanmax([abs(r["crpss"]) for r in rows if r["p"] == pk and np.isfinite(r["crpss"])] or [np.nan])
            for pk in PKEYS}
    body = []
    for m in methods:
        tds = []
        for pk in PKEYS:
            r = val.get((pk, m))
            if not r or not np.isfinite(r["crpss"]):
                tds.append("<td class=na>–</td>")
                continue
            star = "★" if r["역할"] == "운영" else ""
            tds.append(f"<td{tint(r['crpss'], vmax[pk])}><b>{f3(r['crpss'], 4)}{star}</b> "
                       f"<span class=av>(A {f3(r['crpss_a'])})</span></td>")
        opm = any(val.get((pk, m), {}).get("역할") == "운영" for pk in PKEYS)
        body.append(f"<tr{' class=op' if opm else ''}><td>{m} {SHORT[fam(m)]}</td>{''.join(tds)}</tr>")
    t2 = ("<table><thead><tr><th>기법</th>" + "".join(f"<th>{pn[pk]}</th>" for pk in PKEYS)
          + f"</tr></thead><tbody>{''.join(body)}</tbody></table>")

    def grid(title, sub, cols, getter, getter0=None, fmt_col=str):
        trs = []
        for pk in PKEYS:
            s = ops.get(pk)
            if not s:
                continue
            vals = [getter(s, c) for c in cols]
            vm = np.nanmax(np.abs([v for v in vals if v is not None and np.isfinite(v)] or [1]))
            tds = []
            for c, v in zip(cols, vals):
                if v is None or not np.isfinite(v):
                    tds.append("<td class=na>–</td>")
                    continue
                z = getter0(s, c) if getter0 else None
                tds.append(f"<td{tint(v, max(vm, 0.05))}><b>{f3(v)}</b>"
                           + (f"<small>RAW {f3(z)}</small>" if z is not None and np.isfinite(z) else "") + "</td>")
            trs.append(f"<tr><td>{pn[pk]} ({s['op']})</td>{''.join(tds)}</tr>")
        head = "<th>대상 (운영)</th>" + "".join(f"<th>{fmt_col(c)}</th>" for c in cols)
        return (f"<h2>{title}<span>{sub}</span></h2><table><thead><tr>{head}</tr></thead>"
                f"<tbody>{''.join(trs)}</tbody></table>")

    lead_cols = list(range(8))
    lk = lambda s, i: list(s["lead"].values())[i] if i < len(s["lead"]) else np.nan
    t3a = grid("③-A 리드 타임별 CRPSS (실험 B, 운영)", "1개월 전망 목표 W03–W06 (W01–W02 참고, W07–W08 확장) · 3개월 전망 목표 M01–M03",
               lead_cols, lk, fmt_col=lambda i: f"W{i + 1:02d} <small>{LEAD_ROLE[f'W{i + 1:02d}']}</small>"
               + (f"<br>M{i + 1:02d} <small>목표</small>" if i < 3 else ""))
    t3b = grid("③-B 계절별 CRPSS (실험 B)", "목표 리드 평균 · 작은 글씨는 RAW", SEASONS, lambda s, c: s["season"].get(c),
               lambda s, c: s["season0"].get(c))
    years = sorted({y for s in ops.values() for y in s["year"]})
    t3c = grid("③-C 연도별 CRPSS (실험 B 2022–2026)", "목표 리드 평균 · 2026은 11월까지, 작은 글씨는 RAW", years,
               lambda s, c: s["year"].get(c), lambda s, c: s["year0"].get(c))
    tm, tw = ops.get("t15m_mon", {}).get("row", {}), ops.get("t15m_week", {}).get("row", {})
    pw = ops.get("prcp_week", {})
    foot = (f"<div><b>1. 기온은 M1로 충분</b>: 실예측 CRPSS 주별 {f3(tw.get('crpss', np.nan))}, 월별 "
            f"{f3(tm.get('crpss', np.nan))}. 분산·분위 보정 후보(M2_infl)는 B에서 M1보다 유의하게 낫지 않았다. "
            f"월별은 추세평년 기준으로도 {f3(tm.get('crpss_dt', np.nan))}가 남는다.</div>"
            f"<div><b>2. 강수는 평년 수준</b>: 모든 기법의 CRPSS가 0 근처다. 강수 주별만 인접 발행을 함께 학습한 "
            f"{pw.get('op', 'M1_k1')}가 우월 조건을 통과해 채택됐다. HSS·ACC는 약한 양수로 범주·방향 정보가 조금 남는다.</div>"
            "<div><b>3. 독립 점검</b>: 학습에 쓰지 않은 ASOS 62지점에서도 기온 숙련도가 유지된다. "
            "강수는 앙상블 퍼짐이 실제 오차보다 넓어(과소신뢰) 퍼짐 조정이 다음 과제다.</div>")
    return f"""<!DOCTYPE html><html lang=ko><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>GloSea6 편향보정 한 페이지 종합 요약표</title>
<link href="https://cdn.jsdelivr.net/npm/pretendard@1.3.9/dist/web/static/pretendard.min.css" rel=stylesheet>
<style>{ONE_CSS}</style></head><body><div class=page>
<div class=hdr><div><h1>GloSea6 기온·강수 편향보정 전체 결과 한 페이지 종합 요약표 (ERA5 0.25° 한반도 403격자)</h1>
<p>계획서 v4.6 · 경로 G1 · 실험 A 재예측 1993–2016 한 해 빼기 · 실험 B 실예측 230회(2022–2026) · 선정 규칙 SHA-256 {sha[:16]}…</p></div>
<div class=btns><a href='index.html'>대시보드 열기</a><button type=button onclick='window.print()'>인쇄 / PDF 저장 (A4 가로)</button></div></div>
<section><h2>① 변수 × 상품별 최종 채택 · 다지표 결과표<span>목표 리드(1개월 전망 W03–W06, 3개월 전망 M01–M03; W01–W02 참고) · 지표는 실험 B 기준</span></h2>{t1}
<p class=legend>기술점수는 0이 1991–2020 평년 수준. 추세평년은 평년을 목표연도까지 추세 보정한 기준. 퍼짐비 1이 이상적. 남북은 남한 178·북한 225격자.</p></section>
<div class=cols><section><h2>② 전 기법 × 상품 실험 B CRPSS 성적표<span>(괄호: 실험 A) · ★ 운영</span></h2>{t2}</section>
<section>{t3a}<div style='height:8px'></div>{t3b}<div style='height:8px'></div>{t3c}</section></div>
<div class=foot>{foot}</div></div></body></html>"""


# ---------------------------------------------------------------- page

CSS = """
:root{color-scheme:light;--bg:#eef2f6;--panel:#fff;--ink:#1d2733;--ink2:#5b6876;--line:#e1e7ee;--navy:#13294b;--teal:#0f8a7e;--red:#c62828;--mark:#0b8fd8;--neutral:#d5dae0;--chip:#e8eef6}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 "Pretendard","Noto Sans KR",system-ui,sans-serif;overflow-x:clip}
.wrap{max-width:1440px;margin:0 auto;padding:0 20px}
header.top{background:linear-gradient(110deg,#13294b 0%,#123a5c 55%,#0f5c6e 100%);color:#fff;padding:22px 0 18px}
header.top h1{font-size:clamp(19px,2.1vw,25px);font-weight:800;margin:0 0 8px;letter-spacing:-.01em}
.meta{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13px;opacity:.92;align-items:center}
.meta b{font-weight:700}
.sha{background:rgba(255,255,255,.16);border-radius:999px;padding:2px 10px;font-size:12px}
.btn{display:inline-block;margin-top:12px;background:#0f8a7e;color:#fff;font-weight:700;font-size:12.5px;border-radius:6px;padding:6px 12px;text-decoration:none}
.btn:hover{background:#0c7569}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:18px 0 0}
.kpi{background:var(--panel);border-radius:10px;border-top:4px solid var(--navy);box-shadow:0 1px 4px rgba(20,40,70,.08);padding:14px 16px}
.kpi.prcp{border-top-color:var(--teal)}
.kpi .lab{font-size:13px;color:var(--ink2);font-weight:600}
.kpi .num{font-size:28px;font-weight:800;letter-spacing:-.02em;margin:4px 0 6px;display:flex;align-items:center;gap:10px;font-variant-numeric:tabular-nums}
.chip{font-size:12px;font-weight:700;background:var(--chip);color:var(--navy);border-radius:999px;padding:2px 10px;letter-spacing:0}
.kpi .ln{font-size:12.5px;color:var(--ink);margin-top:2px}
.vd{font-size:11.5px;font-weight:700;border-radius:4px;padding:0 6px}.vd.ok{background:#e2f3ef;color:#0b6b5f}.vd.no{background:#fde7e7;color:var(--red)}
@media(max-width:1000px){.kpis{grid-template-columns:1fr 1fr}}
.callout{margin:14px 0 0;background:#fff6f5;border-left:4px solid var(--red);border-radius:6px;padding:10px 14px;font-size:13.5px}
.callout .hd{color:var(--red)}.callout .em{color:var(--red)}
.bar{position:sticky;top:0;z-index:5;background:var(--bg);padding:12px 0 10px;border-bottom:1px solid var(--line)}
.dims,.seg{display:flex;flex-wrap:wrap;gap:8px}
.seg{margin-top:8px}
.dims button{font:inherit;font-size:13.5px;font-weight:600;border:1px solid var(--line);background:var(--panel);color:var(--ink);padding:7px 14px;border-radius:8px;cursor:pointer}
.dims button[aria-pressed=true]{background:var(--navy);color:#fff;border-color:var(--navy)}
.seg button{font:inherit;font-size:12.5px;border:1px solid var(--line);background:var(--panel);color:var(--ink2);padding:3px 11px;border-radius:999px;cursor:pointer}
.seg button[aria-pressed=true]{background:var(--teal);color:#fff;border-color:var(--teal);font-weight:700}
.seg .lb{font-size:12.5px;color:var(--ink2);align-self:center;margin-right:2px}
button:focus-visible{outline:2px solid var(--teal);outline-offset:2px}
.dimnote{font-size:13.5px;color:var(--ink2);margin:16px 0 12px}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));grid-auto-flow:row dense;gap:16px;padding-bottom:48px}
@media(max-width:1000px){.grid{grid-template-columns:1fr}}
.fig{background:var(--panel);border-radius:10px;box-shadow:0 1px 4px rgba(20,40,70,.08);padding:16px 18px 12px}
.fig.wide{grid-column:1/-1}
.fig[hidden],[data-show][hidden]{display:none}
.fig .prod{display:inline-block;font-size:11.5px;font-weight:700;color:var(--navy);background:var(--chip);border-radius:4px;padding:1px 7px;margin:0 0 6px}
.fig h3{font-size:15.5px;font-weight:800;line-height:1.3;margin:0}
.fig .sub{font-size:12.5px;color:var(--ink2);margin:3px 0 0}
.fig .take{font-size:13.5px;font-weight:700;margin:8px 0 4px;color:var(--navy)}
.fig img{width:100%;height:auto;display:block;margin-top:6px}
.ph{display:flex;justify-content:space-between;align-items:baseline;gap:10px;margin-bottom:8px}
.hint{font-size:12px;color:var(--ink2)}
.tg{display:flex;flex-wrap:wrap;gap:6px;margin:0 0 6px}
.tg button{font:inherit;font-size:12.5px;font-weight:600;border:1px solid var(--line);background:#f6f8fb;color:var(--ink);padding:3px 11px;border-radius:999px;cursor:pointer}
.tg .tgp[aria-pressed=true]{background:var(--navy);color:#fff;border-color:var(--navy)}
.tg .tgm[aria-pressed=true]{background:var(--teal);color:#fff;border-color:var(--teal)}
figure{margin:0}figcaption{font-size:13px;font-weight:700;color:var(--navy);margin-top:4px}
.legend{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:12.5px;color:var(--ink2);margin:6px 0 0}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
.note{font-size:12.5px;color:var(--ink2);margin:8px 0 0}
details{margin-top:8px;font-size:12.5px}
summary{cursor:pointer;color:var(--ink2)}
.tbl{overflow-x:auto;margin-top:6px}
table{border-collapse:collapse;width:100%;font-size:12.5px;font-variant-numeric:tabular-nums}
th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{font-weight:700;color:#33414f;background:#f3f6fa}
th:first-child,td:first-child{text-align:left}
tr.hl td{font-weight:700;color:var(--navy)}
code{font-size:11.5px}
.hm td{border:1px solid #fff}
.hm td small{display:block;font-size:10.5px;color:var(--ink2)}
.hm tr.op td:first-child,.dict tr.op td{background:#eef4fb}
.hm tr.op td:first-child{font-weight:800;box-shadow:inset 3px 0 var(--navy)}
.hm td.opc{outline:2px solid var(--navy);outline-offset:-2px;font-weight:800}
td.na{color:#9aa5b1;text-align:center}
.dict th{text-align:left}.dict td{white-space:normal;text-align:left;vertical-align:top;padding:8px}
.dict td small{display:block;color:var(--ink2);font-size:11.5px;margin-top:2px}
.dict td.fx{font-family:ui-monospace,Menlo,monospace;font-size:12px}
.cat{display:inline-block;font-size:11.5px;font-weight:700;background:#e6f1fb;color:#1d5c99;border-radius:4px;padding:1px 7px;white-space:nowrap}
.read{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;font-size:13px;color:var(--ink2)}
.read b{color:var(--ink);display:block;font-size:14px}
@media(max-width:1000px){.read{grid-template-columns:1fr}}
.big{max-height:78vh;overflow:auto;border:1px solid var(--line);border-radius:6px}
.big table{font-size:12px}
.big thead th{position:sticky;top:0;z-index:2;text-align:center}
.big thead tr+tr th{top:29px}
.big th.grp{border-bottom:2px solid var(--navy);color:var(--navy)}
.big td:first-child,.big th:first-child{position:sticky;left:0;background:var(--panel);z-index:1}
.big thead th:first-child{z-index:3;background:#f3f6fa}
.big tr.gh td{background:var(--chip);font-weight:800;color:var(--navy);text-align:left;position:static}
.big tr.op td:first-child{box-shadow:inset 3px 0 var(--navy);font-weight:800}
.big td.best{font-weight:800}
.neg{color:var(--red)}
.role{font-size:11px;padding:1px 7px;border-radius:999px;background:var(--chip)}
.lr{font-size:10.5px;font-weight:700;padding:0 6px;border-radius:999px;margin-left:4px}.lr.목표{background:#0f8a7e;color:#fff}
.lr.참고{background:#e3e7ec;color:#5b6876}.lr.확장{background:#f1ece3;color:#7a6440}
tr.tgt td:first-child{box-shadow:inset 3px 0 0 #0f8a7e}
th.ltg{background:#dcefeb!important;color:#0b5f57}th.lrf{color:#8794a3}th small{display:block;font-size:10px;font-weight:600;opacity:.8}
th.tm,td.tm{border-left:2px solid #0f8a7e}
.role.r0{background:var(--navy);color:#fff;font-weight:700}
.role.r1{border:1px solid var(--teal);background:none;color:var(--teal)}
footer{border-top:1px solid var(--line);color:var(--ink2);font-size:12.5px;padding:16px 0 36px}
"""

JS = """
const st={p:'all',d:'summary'};
const figs=[...document.querySelectorAll('.fig')];
const note=document.getElementById('dimnote');
function setPanel(pn,k,v){const s=JSON.parse(pn.dataset.state);s[k]=v;pn.dataset.state=JSON.stringify(s);
  pn.querySelectorAll('[data-k]').forEach(b=>b.setAttribute('aria-pressed',s[b.dataset.k]===b.dataset.v));
  const want=pn.dataset.keys.split(',').map(x=>s[x]).join('|');
  pn.querySelectorAll('[data-show]').forEach(e=>{e.hidden=e.dataset.show!==want;});}
document.querySelectorAll('[data-panel]').forEach(pn=>{
  pn.querySelectorAll('[data-k]').forEach(b=>b.addEventListener('click',()=>setPanel(pn,b.dataset.k,b.dataset.v)));
  const s=JSON.parse(pn.dataset.state);Object.keys(s).forEach(k=>setPanel(pn,k,s[k]));});
function apply(){
  document.querySelectorAll('[data-sp]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.sp===st.p));
  document.querySelectorAll('[data-sd]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.sd===st.d));
  note.textContent=NOTES[st.d];
  figs.forEach(f=>{const ds=f.dataset.d.split(' ');const p=f.dataset.p;
    f.hidden=!(ds.includes(st.d)&&(st.p==='all'||p===st.p||p==='all'));});
  document.querySelectorAll('tr[data-p]').forEach(r=>{r.hidden=!(st.p==='all'||r.dataset.p===st.p);});
  if(st.p!=='all')document.querySelectorAll('[data-panel][data-keys*="prod"]').forEach(pn=>setPanel(pn,'prod',st.p));
  history.replaceState(null,'','#'+st.p+'/'+st.d);
}
document.querySelectorAll('[data-sp]').forEach(b=>b.addEventListener('click',()=>{st.p=b.dataset.sp;apply();}));
document.querySelectorAll('[data-sd]').forEach(b=>b.addEventListener('click',()=>{st.d=b.dataset.sd;apply();window.scrollTo({top:document.querySelector('.bar').offsetTop,behavior:'smooth'});}));
const h=location.hash.slice(1).split('/');
if(h.length===2&&document.querySelector('[data-sp="'+h[0]+'"]')&&document.querySelector('[data-sd="'+h[1]+'"]')){st.p=h[0];st.d=h[1];}
apply();
// CSV: plain links work when the file is opened directly; inside the artifact viewer they need the downloads capability
if(window.claude&&window.claude.use){
  const links=[...document.querySelectorAll('a[data-dl]')];
  links.forEach(a=>a.addEventListener('click',e=>{if(!a.dataset.ready)e.preventDefault();}));
  window.claude.use('downloads').then(dl=>{
    links.forEach(a=>{
      const msg=a.nextElementSibling;
      if(!dl){msg.textContent=' (이 보기에서는 내려받기를 쓸 수 없다)';a.removeAttribute('href');return;}
      a.dataset.ready='1';
      a.addEventListener('click',async e=>{
        e.preventDefault();msg.textContent='';
        try{const blob=await (await fetch(a.getAttribute('href'))).blob();
          await dl.save({filename:a.getAttribute('href'),data:blob});}
        catch(err){if(err&&err.code!=='declined')msg.textContent=' 저장하지 못했다';}
      });
    });
  });
}
"""


def table_html(spec):
    rows = spec.get("data") or []
    if not rows:
        return ""
    enc = spec["encoding"]
    t = spec["type"]
    if t == "heatmap":
        rk, ck, vk = enc["y"], enc["x"], enc["value"]
    elif enc.get("series"):
        rk, ck, vk = enc["x"], enc["series"], enc["y"]
    else:
        rk, ck, vk = None, None, None
    f = lambda v: "–" if v is None else (f"{v:.3f}" if isinstance(v, float) else html.escape(str(v)))
    if rk:
        cols = list(dict.fromkeys(r[ck] for r in rows))
        rws = list(dict.fromkeys(r[rk] for r in rows))
        cell = {(r[rk], r[ck]): r[vk] for r in rows}
        head = f"<th>{html.escape(rk)}</th>" + "".join(f"<th>{html.escape(str(c))}</th>" for c in cols)
        body = "".join(f"<tr><td>{html.escape(str(a))}</td>" + "".join(f"<td>{f(cell.get((a, c)))}</td>" for c in cols)
                       + "</tr>" for a in rws)
    else:
        keys = list(rows[0].keys())
        head = "".join(f"<th>{html.escape(k)}</th>" for k in keys)
        body = "".join("<tr>" + "".join(f"<td>{f(r.get(k))}</td>" for k in keys) + "</tr>" for r in rows)
    return (f"<details><summary>표로 보기</summary><div class=tbl><table><thead><tr>{head}</tr></thead>"
            f"<tbody>{body}</tbody></table></div></details>")


def legend_html(spec):
    enc, o = spec["encoding"], spec.get("options", {})
    if spec["type"] != "bar" or not enc.get("series"):
        return ""
    names = list(dict.fromkeys(r[enc["series"]] for r in spec["data"]))
    hl = o.get("highlight")
    items = "".join(f"<span><i style='background:var({'--mark' if n == hl else '--neutral'})'></i>{html.escape(str(n))}</span>"
                    for n in names)
    if o.get("line") is not None:
        items += f"<span>가로선 {o['line']:.3g}</span>"
    return f"<div class=legend>{items}</div>"


def write_html(B, infos, rows, sel, s2, sha):
    pkey = {f"{VAR_KO[v]} {SCALE_KO[sc]}": f"{v}_{sc}" for v in VAR_KO for sc in SCALE_KO}   # tab name -> product
    pkey["종합"] = "all"
    ops = op_stats(infos, rows, sel)
    arts = [rank_panel_html(rows, sel), heat_panel_html(rows, sel), dict_html(rows, infos, sel)]
    order = {k: i for i, (k, _) in enumerate(PRODUCTS)}
    tabs = sorted(B.sections, key=lambda t: order.get(pkey.get(t, "all"), 0))
    for tab in tabs:
        p = pkey.get(tab, "all")
        plabel = "" if p == "all" else dict(PRODUCTS)[p]
        for sec, items in B.sections[tab].items():
            d0 = SEC2DIM.get(sec, "summary")
            for kind, x, note in items:
                if kind == "chart":
                    spec = B.specs[x]
                    c = spec["card"]
                    dd = next((dm for suf, dm in NAME2DIM if x.endswith(suf)), d0)
                    cls = " wide" if is_wide(x, spec) else ""
                    alt = html.escape(f"{c['title']}. {c.get('takeaway', '')}")
                    body = (f"<img src='charts/{x}.png' alt='{alt}' loading=lazy>"
                            + legend_html(spec) + (f"<p class=note>{html.escape(note)}</p>" if note else "")
                            + table_html(spec))
                    title, sub, take = c["title"], c.get("subtitle", ""), c.get("takeaway")
                else:
                    dd, cls = d0, (" wide" if x.get("cls") == "wide" else "")
                    title, sub, take, body = x["title"], x["subtitle"], x.get("takeaway"), x["body"]
                arts.append(
                    f"<article class='fig{cls}' data-p='{p}' data-d='{dd}' data-key=0>"
                    + (f"<span class=prod>{plabel}</span>" if plabel else "")
                    + f"<h3>{html.escape(title)}</h3><p class=sub>{html.escape(sub)}</p>"
                    + (f"<p class=take>{html.escape(take)}</p>" if take else "") + body + "</article>")
    read = ("<article class='fig wide' data-p='all' data-d='summary' data-key='0'><h3>읽는 법</h3><div class=read>"
            "<div><b>CRPSS·RPSS</b>1991–2020 평년분포 대비 확률예측 오차 감소율. 0이면 평년 수준, 양수면 평년보다 낫다. "
            "공식 집계는 영역 → 목표기간 → 달력월 → 리드 순 평균.</div>"
            "<div><b>실험 A·A-T·B</b>A는 재예측 한 해 빼기 교차검증(1993–2016), A-T는 2017–2021 블라인드, "
            "B는 2022–2026 실예측 230회. 기법 선정은 A만으로, 채택 판정은 B로 한다.</div>"
            "<div><b>BSS·HSS·ACC·MAE</b>BSS는 3분위 범주 확률의 브라이어 기술점수, HSS는 최대확률 범주 적중의 우연 대비 기술, "
            "ACC는 앙상블평균 이상값 상관, MAE는 앙상블평균 절대오차. 전체 23개 지표는 5번 탭 종합표.</div></div></article>")
    arts.append(read)
    # resolve rank-chart takeaways
    doc_arts = "".join(arts)
    for n, spec in B.specs.items():
        if n.startswith("rank_"):
            doc_arts = doc_arts.replace(f"{{take:{n}}}", html.escape(spec["card"].get("takeaway", "")))
    seg = "<span class=lb>상품</span>" + "".join(
        f"<button type=button data-sp='{k}' aria-pressed=false>{lab}</button>" for k, lab in PRODUCTS)
    dims = "".join(f"<button type=button data-sd='{k}' aria-pressed=false>{lab}</button>" for k, lab in DIMS)
    srcs = ", ".join(sorted({f"A={inf['a_tag']}" for inf in infos.values()} | {f"B={inf['b_tag']}"
                                                                                for inf in infos.values()}))
    nm = len({r["기법"] for r in rows})
    doc = f"""<!DOCTYPE html><html lang=ko><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>GloSea6 편향보정 성능 대시보드</title>
<link href="https://cdn.jsdelivr.net/npm/pretendard@1.3.9/dist/web/static/pretendard.min.css" rel=stylesheet>
<style>{CSS}</style></head><body>
<header class=top><div class=wrap><h1>GloSea6 편향보정 다기법 종합 성능 대시보드 (리드별 · 계절별 · 연도별 · 검증방법별)</h1>
<div class=meta><span>대상: <b>ERA5 0.25° 한반도 육상 403격자</b> (남한 178 · 북한 225, 경로 G1)</span>
<span>목표 리드: <b>1개월 전망 W03–W06 · 3개월 전망 M01–M03</b> (W01–W02 참고)</span>
<span>기법: <b>M0–M10 {nm}개 조합</b></span><span>평가: 실험 A 재예측 1993–2016 · 실험 B 실예측 230회(2022–2026)</span>
<span class=sha>선정 규칙 SHA-256 {sha[:12]}…</span></div>
<a class=btn href='summary_onepage.html'>한 페이지 종합표 열기 ↗</a>
</div></header><div class=wrap>{kpi_html(ops, s2)}{callout_html(ops, s2)}</div>
<div class=bar><div class=wrap><div class=dims role=group aria-label=관점>{dims}</div>
<div class=seg role=group aria-label=상품>{seg}</div></div></div>
<main class=wrap><p class=dimnote id=dimnote></p><div class=grid>{doc_arts}</div></main>
<footer class=wrap>자료: results/scores ({srcs}), results/verify, results/track_r. 생성: scripts/dashboard.py.
차트 ztd-charts, 지도 matplotlib(해안선 Natural Earth 10m, 시도 통계청 2018, 북한 geoBoundaries). 판정 규칙: configs/selection_rule.yaml, reports/stage2.md.</footer>
<script>const NOTES={json.dumps(DIM_NOTE, ensure_ascii=False)};{JS}</script></body></html>"""
    (OUT / "index.html").write_text(doc)
    (OUT / "summary_onepage.html").write_text(onepage_html(rows, ops, s2, sha))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-tag", default="main")
    ap.add_argument("--b-tag", default="s1b")
    ap.add_argument("--at-tag", default="stage1a")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--no-render", action="store_true")
    args = ap.parse_args()
    pc = paths.RESULTS / "selection_candidates.yaml"
    cand = (yaml.safe_load(pc.read_text()) or {}).get("candidates", {}) if pc.exists() else {}
    ps = paths.RESULTS / "selection.yaml"            # final Stage 2 decision overrides the candidates
    if ps.exists():
        for k, v in (yaml.safe_load(ps.read_text()) or {}).items():
            if isinstance(v, dict) and v.get("candidate"):
                cand.setdefault(k, {})["primary"] = v["candidate"]
    dom = ObsGrid.load(paths.OBS_NC).domain
    w = np.cos(np.deg2rad(dom.cell_lat))
    B = Builder(args)
    infos = {}
    for var in paths.VARS:
        for scale in paths.SCALES:
            infos[(var, scale)] = build_vs(B, var, scale, cand, dom, w)
            print(f"built {var} {scale}: focus {infos[(var, scale)]['focus']}", flush=True)
    sel = (yaml.safe_load(ps.read_text()) if ps.exists() else {}) or {}
    rows = method_rows(infos, sel)
    build_rank(B, rows, sel)
    build_lead_tables(B, infos, rows, sel)
    build_tables(B, rows, infos, sel)       # first so the summary table leads tab 5
    build_overview(B, infos, cand)
    errs = [] if args.no_render else B.render()
    for e in errs:
        print("render error", e, file=sys.stderr)
    for (var, scale), inf in infos.items():
        if f"{var}_{scale}" in sel:
            inf["op"] = sel[f"{var}_{scale}"]["method"]
    import hashlib
    sha = hashlib.sha256((paths.CLAUDE / "configs" / "selection_rule.yaml").read_bytes()).hexdigest()
    write_html(B, infos, rows, sel, stage2_verdicts(), sha)
    print(f"{len(B.specs)} charts -> {OUT / 'index.html'}")


if __name__ == "__main__":
    main()
