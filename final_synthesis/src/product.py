"""최종 설정의 발행분 산출물: 입력 검증, 구성, 영역 요약, 발행 전 검사. 05_final_product.py가 쓴다.

형식과 검사는 계획서(docs/implementation_plan.md) §3.5, §8.3을 따른다.
  - 멤버 좌표는 원 멤버 번호다. 분위수, 품질·대체 플래그, 남북 마스크, 실행 기록(run_manifest.json)을 남긴다.
  - 영역 요약은 멤버별 영역평균을 먼저 구한 뒤 계산한다. 평년 경계도 연도별 영역평균에서 구한다.
    격자 확률의 영역 평균(grid_prob_*)은 다른 양이므로 이름을 달리해 함께 적는다.
  - 혼합 가중이 한 줄이라도 없거나 겹치거나 0~1을 벗어나면 계산을 시작하지 않는다.
  - 검사를 하나라도 통과하지 못하면 IssueError를 낸다. 발행 폴더는 검사를 통과한 뒤에만 바뀐다.
"""
import hashlib
import importlib.util
import json
import shutil
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from synth import FS, LEADS, ROOT, selection

QLEVELS = np.array([0.05, 0.1, 1 / 3, 0.5, 2 / 3, 0.9, 0.95]); QNAMES = ["q05", "q10", "q33", "q50", "q66", "q90", "q95"]   # P5·P95는 2027 산출물 요구 (분위 범위, P5 값)
CATS = ("bn", "nn", "an"); REGIONS = ("all", "south", "north")
SPREAD_WARN = 1.2          # 영역평균 앙상블 표준편차 / 평년 표준편차가 이 값을 넘으면 경고 (§8.3). 실패로 처리하지 않는다
MIN_CLIM_MM = 0.1          # 강수 평년이 이보다 작으면 평년비를 정의하지 않는다 (§3.5)
MAX_MODEL_DIFF = 1e-3      # 구현 간 보정 멤버 차이의 허용값 (℃, mm). 넘으면 발행을 멈춘다
UNIT = {"t15m": "degC", "prcp": "mm"}
CODE = ["src/product.py", "src/05_final_product.py", "src/synth.py", "src/02_score.py"]


class IssueError(RuntimeError):
    """발행을 멈춰야 하는 사유."""


def scorer():
    spec = importlib.util.spec_from_file_location("score", FS / "src/02_score.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()


def expected_dates(init, scale):
    """발행일과 리드에서 정해지는 목표 기간 (KST, 양끝 포함). W01은 발행일을 포함한 주, M01은 발행일 다음 달이다."""
    t = pd.Timestamp(init); out = []
    for j in range(len(LEADS[scale])):
        s = t + pd.Timedelta(weeks=j) if scale == "week" else t + pd.offsets.MonthBegin(j + 1)
        e = s + pd.Timedelta(days=6) if scale == "week" else s + pd.offsets.MonthEnd(0)
        out.append((s.strftime("%Y%m%d"), e.strftime("%Y%m%d")))
    return out


def lead_weights(table, product, init, leads):
    """혼합 가중을 계산 전에 검증한다. 리드마다 정확히 한 줄, 0~1의 유한값이어야 한다."""
    need = {"product", "init", "lead", "w"}
    if not need <= set(table.columns): raise IssueError(f"혼합 가중 표에 열이 없다: {sorted(need - set(table.columns))}")
    g = table[(table["product"] == product) & (table["init"].astype(str) == str(init))]
    have = g["lead"].astype(str); errs = []
    missing = [l for l in leads if l not in set(have)]; dup = sorted(have[have.duplicated()].unique()); extra = sorted(set(have) - set(leads))
    if missing: errs.append(f"가중이 없는 리드 {missing}")
    if dup: errs.append(f"가중이 겹친 리드 {dup}")
    if extra: errs.append(f"알 수 없는 리드 {extra}")
    if not errs:
        w = pd.to_numeric(g.set_index(have)["w"], errors="coerce").reindex(leads).values.astype(float)
        bad = [l for l, x in zip(leads, w) if not (np.isfinite(x) and 0 <= x <= 1)]
        if bad: errs.append(f"0~1을 벗어나거나 숫자가 아닌 가중 {bad}")
    if errs: raise IssueError(f"{product} {init}의 혼합 가중: " + "; ".join(errs))
    return w


def tercile(x, lo, hi):
    """축 0(멤버 또는 평년 표본)의 범주 비율 [3, ...]. 하한 미만 BN, 상한 초과 AN, 두 경계를 포함한 나머지 NN (§3.5)."""
    bn = (x < lo).mean(0); an = (x > hi).mean(0)
    return np.stack([bn, 1 - bn - an, an])


def read_sources(paths, O, var, init, scale):
    """구현별 산출 파일을 원 멤버 번호 순으로 읽는다. 번호 중복, 구현 간 번호·기간·격자 불일치, 육상 결측은 발행 중단 사유다."""
    src = []
    for name, path in paths.items():
        if not Path(path).is_file(): raise IssueError(f"{name}: 보정 멤버 파일이 없다 ({path})")
        with xr.open_dataset(path) as d:
            ids = d["member"].values.astype(int)
            if len(set(ids.tolist())) != len(ids): raise IssueError(f"{name}: 멤버 번호가 겹친다")
            if not (np.allclose(d["latitude"].values, O.lat2d[:, 0]) and np.allclose(d["longitude"].values, O.lon2d[0])
                    and np.array_equal(d["land_mask"].values > 0, O.mask)):
                raise IssueError(f"{name}: 위경도 또는 육상 마스크가 관측 파일과 다르다")
            o = np.argsort(ids)
            x = d["corrected_members"].transpose("member", "lead", "latitude", "longitude").values[o][..., O.mask].astype(np.float64)
            ymd = lambda k: [str(v)[:10].replace("-", "") for v in d[k].values]
            flag = d["fallback_flag"].transpose("lead", "latitude", "longitude").values[:, O.mask] if "fallback_flag" in d else None
            src.append(dict(name=name, path=str(path), ids=ids[o], x=x, dates=list(zip(ymd("valid_start"), ymd("valid_end"))), flag=flag,
                            original_lead=d["original_lead"].values.astype(int) if "original_lead" in d else None,
                            outlook_lead=d["outlook_lead"].values.astype(int) if "outlook_lead" in d else None,
                            flag_attrs={k: str(v) for k, v in d["fallback_flag"].attrs.items()} if "fallback_flag" in d else {},
                            attrs={k: str(v) for k, v in d.attrs.items()}))
        if not np.isfinite(x).all(): raise IssueError(f"{name}: 육상 격자의 보정 멤버에 결측이 있다")
        if var == "prcp" and x.min() < 0: raise IssueError(f"{name}: 음의 강수가 있다")
    a = src[0]
    if a["dates"] != expected_dates(init, scale): raise IssueError(f"{a['name']}: 목표 기간이 발행일·리드와 맞지 않는다")
    for b in src[1:]:
        if not np.array_equal(a["ids"], b["ids"]): raise IssueError(f"{a['name']}와 {b['name']}의 원 멤버 번호가 다르다")
        if a["dates"] != b["dates"]: raise IssueError(f"{a['name']}와 {b['name']}의 목표 기간이 다르다")
    diff = max([float(np.abs(a["x"] - b["x"]).max()) for b in src[1:]] or [0.0])
    if diff > MAX_MODEL_DIFF: raise IssueError(f"구현 간 보정 멤버 차이가 {diff:.3g}로 허용값 {MAX_MODEL_DIFF}를 넘는다")
    return src, diff


def region_masks(O):
    return {r: np.asarray(O.regions[r], bool) for r in REGIONS}


def area_rows(product, lead, dates, x, c0, w, O, extra):
    """한 리드의 영역 요약. x [멤버, 403], c0 [30, 403]. 멤버별·연도별 영역평균을 먼저 구한다."""
    var = product.split("_")[0]; rows = []
    for r, m in region_masks(O).items():
        aw = O.w[m] / O.w[m].sum(); xm = x[:, m] @ aw; cc = c0[:, m] @ aw
        lo, hi = np.quantile(cc, [1 / 3, 2 / 3]); pm = tercile(xm, lo, hi); pf = (1 - w) * pm + w * tercile(cc, lo, hi)
        mean, clim = float(xm.mean()), float(cc.mean()); ok = var == "prcp" and clim >= MIN_CLIM_MM
        spread = float(xm.std(ddof=1) / cc.std(ddof=1))
        rows.append(dict(product=product, lead=lead, region=r, cells=int(m.sum()), valid_start=dates[0], valid_end=dates[1], n_members=len(xm),
                         unit=UNIT[var], ens_mean=mean, clim_mean=clim, departure=mean - clim,
                         pct_of_normal=100 * mean / clim if ok else np.nan, departure_pct=100 * mean / clim - 100 if ok else np.nan,
                         **dict(zip(QNAMES, np.quantile(xm, QLEVELS))), clim_p33=lo, clim_p66=hi,
                         **{f"prob_{k}_members": v for k, v in zip(CATS, pm)}, **{f"prob_{k}": v for k, v in zip(CATS, pf)},
                         **{f"grid_prob_{k}": float(extra["grid"][i][m] @ aw) for i, k in enumerate(CATS)},
                         mix_weight=float(w), spread_ratio=spread, spread_warning=bool(spread > SPREAD_WARN),
                         fallback_cells=int((extra["fallback"][m] > 0).sum()), undefined_ratio_cells=int((extra["quality"][m] > 0).sum()),
                         max_diff_3models=extra["diff"]))
    return rows


def build(init, product, sel, O, sc, weights):
    """한 상품의 Dataset, 영역 요약, 실행 기록 항목을 만든다."""
    var, scale = product.split("_"); leads = LEADS[scale]; L = len(leads); land = O.mask
    w = lead_weights(weights, product, init, leads) if sel["mix"] else np.zeros(L)        # 가중은 계산 전에 검증한다
    paths = {s: sc.SETS[s] / init / f"ocp_{sc.FVAR[var]}_{scale}_{init}.nc" for s in sel["sets"]}
    src, diff = read_sources(paths, O, var, init, scale); a = src[0]; x = a["x"]; M = x.shape[0]
    if x.shape[1] != L: raise IssueError(f"{product}: 리드 수가 {x.shape[1]}로 {L}과 다르다")
    grid = lambda v: (lambda out: (out.__setitem__((..., land), v), out)[1])(np.full(v.shape[:-1] + land.shape, np.nan))
    f = {k: np.empty((L, land.sum())) for k in ("mean", "cm", "lo", "hi")}
    pm, pc, pf = (np.empty((3, L, land.sum())) for _ in range(3)); q = np.empty((len(QLEVELS), L, land.sum())); rows = []
    fb = a["flag"] if a["flag"] is not None else np.zeros((L, land.sum()))
    fb = np.where(np.isfinite(fb), fb, 0).astype(int)
    for l, (s, e) in enumerate(a["dates"]):
        c0, _ = O.clim(var, scale, pd.Timestamp(s), pd.Timestamp(e))
        f["lo"][l], f["hi"][l] = np.quantile(c0, [1 / 3, 2 / 3], axis=0); f["cm"][l] = c0.mean(0); f["mean"][l] = x[:, l].mean(0)
        pm[:, l] = tercile(x[:, l], f["lo"][l], f["hi"][l]); pc[:, l] = tercile(c0, f["lo"][l], f["hi"][l])
        pf[:, l] = (1 - w[l]) * pm[:, l] + w[l] * pc[:, l]; q[:, l] = np.quantile(x[:, l], QLEVELS, axis=0)
        ql = (f["cm"][l] < MIN_CLIM_MM).astype(int) if var == "prcp" else np.zeros(land.sum(), int)
        rows += area_rows(product, leads[l], (s, e), x[:, l], c0, w[l], O, dict(grid=pf[:, l], fallback=fb[l], quality=ql, diff=diff))
    dep = f["mean"] - f["cm"]; undefined = (f["cm"] < MIN_CLIM_MM) if var == "prcp" else np.zeros_like(dep, bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        anom = np.where(undefined, np.nan, 100 * f["mean"] / f["cm"]) if var == "prcp" else dep
    flag2d = lambda v: (lambda out: (out.__setitem__((..., land), v), out)[1])(np.full(v.shape[:-1] + land.shape, -1, "int8"))
    dims = ("lead", "latitude", "longitude"); u = UNIT[var]; f32 = lambda v: grid(v).astype("float32")
    south, north = (np.zeros(land.shape, "int8") for _ in range(2)); south[land] = O.regions["south"]; north[land] = O.regions["north"]
    years = int(a["attrs"]["training_years"]) if "training_years" in a["attrs"] else sel["years"]
    V = {"corrected_members": (("member",) + dims, grid(x), {"units": u, "long_name": "bias-corrected members"}),
         "ens_mean": (dims, f32(f["mean"]), {"units": u}),
         "anomaly": (dims, f32(anom), {"units": "degC" if var == "t15m" else "%", "long_name": "ens_mean - clim_mean" if var == "t15m" else
                                       "percent of normal, 100 * ens_mean / clim_mean (normal = 100); NaN where clim_mean < 0.1 mm"}),
         "departure": (dims, f32(dep), {"units": u, "long_name": "ens_mean - clim_mean"}),
         "quantiles": (("quantile",) + dims, f32(q), {"units": u, "long_name": "member quantiles P10, P33, P50, P66, P90 (type 7)"}),
         **{f"prob_{k}": (dims, f32(pf[i]), {"units": "1", "long_name": "final tercile probability (after climatological mixing where mix_weight > 0)"}) for i, k in enumerate(CATS)},
         **{f"prob_{k}_members": (dims, f32(pm[i]), {"units": "1", "long_name": "member fraction before mixing"}) for i, k in enumerate(CATS)},
         **{f"prob_{k}_clim": (dims, f32(pc[i]), {"units": "1", "long_name": "fraction of the 30 climatological values"}) for i, k in enumerate(CATS)},
         "clim_mean": (dims, f32(f["cm"]), {"units": u}), "clim_p33": (dims, f32(f["lo"]), {"units": u}), "clim_p66": (dims, f32(f["hi"]), {"units": u}),
         "fallback_flag": (dims, flag2d(fb.astype("int8")), {**a["flag_attrs"], "source": a["name"], "note": "-1 outside land"}),
         "quality_flag": (dims, flag2d(undefined.astype("int8")), {"flag_values": "[0 1]", "flag_meanings": "normal undefined_ratio", "note": "-1 outside land"}),
         "mix_weight": (("lead",), w, {"long_name": "weight of the climatological probability"}),
         "original_lead": (("lead",), a["original_lead"] if a["original_lead"] is not None else np.arange(1, L + 1), {}),
         "outlook_lead": (("lead",), a["outlook_lead"] if a["outlook_lead"] is not None else np.full(L, -1), {"note": "-1 = outside the outlook product"}),
         "valid_start": (("lead",), np.array([s for s, _ in a["dates"]], dtype="U8"), {"note": "KST, inclusive"}),
         "valid_end": (("lead",), np.array([e for _, e in a["dates"]], dtype="U8"), {"note": "KST, inclusive"}),
         "land_mask": (("latitude", "longitude"), land.astype("int8"), {}), "land_mask_south": (("latitude", "longitude"), south, {}),
         "land_mask_north": (("latitude", "longitude"), north, {})}
    attrs = {"init": init, "variable": var, "scale": scale, "status": "research output; operational handoff pending independent verification",
             "method": "M1 (mean bias)", "window_k": 0, "actual_k": int(a["attrs"].get("actual_k", 0)), "cumulative": "false", "trend": "none",
             "member_matching": "none", "training_years_setting": sel["years"], "training_years": f"1993-{2016 if years == 24 else 2022}",
             "hcst_regime": "; ".join(f"{s['name']}: {s['attrs'].get('hcst_regime', 'n/a')}" for s in src), "member_count": M,
             "units": "degC (period mean)" if var == "t15m" else "mm (period total)", "implementations": ", ".join(s["name"] for s in src),
             "implementation_config_sha256": "; ".join(f"{s['name']}: {s['attrs'].get('config_sha256', 'n/a')}" for s in src),
             "max_abs_diff_between_implementations": diff, "tercile_reference": "ERA5 1991-2020, same calendar window, type-7 quantiles",
             "probability": "member fraction" + ("; mixed with climatological probability by mix_weight" if sel["mix"] else ""),
             "final_method_sha256": sha256(FS / "config/final_method.yaml"), "evaluation_rule_sha256": sha256(FS / "config/evaluation_rule.yaml"),
             "grid_note": "0.25 degree output. Model spacing about 0.56 x 0.83 degrees. M04-M06 unsupported.",
             "time_note": "Model periods are UTC days, observations KST days (up to 9 hours apart).",
             "source": "GloSea6 (KMA). Contains modified Copernicus Climate Change Service information (ERA5; Hersbach et al. 2020)."}
    D = xr.Dataset({k: (d_, v, at) for k, (d_, v, at) in V.items()},
                   coords={"lead": np.array(leads, dtype="U3"), "latitude": O.lat2d[:, 0], "longitude": O.lon2d[0], "member": a["ids"], "quantile": QLEVELS}, attrs=attrs)
    info = dict(sets=[dict(name=s["name"], file=str(Path(s["path"]).resolve().relative_to(ROOT.resolve())), sha256=sha256(s["path"]),
                           config_sha256=s["attrs"].get("config_sha256"), hcst_regime=s["attrs"].get("hcst_regime"), actual_k=s["attrs"].get("actual_k"),
                           fallback_cells=None if s["flag"] is None else int((np.nan_to_num(s["flag"]) > 0).sum())) for s in src],
                members=M, member_ids=[int(a["ids"].min()), int(a["ids"].max())], training_years=attrs["training_years"], clim_mix=sel["mix"],
                mix_weight=dict(zip(leads, [float(v) for v in w])), max_abs_diff_between_implementations=diff,
                undefined_ratio_cells=int(undefined.sum()))
    return D, rows, info


def check_folder(folder, init, O, sel, weights):
    """발행 전 검사 (§8.3의 QC 불변조건). 파일을 다시 읽어 검산한다. (오류 목록, 경고 목록)을 돌려준다."""
    errors, warns = [], []; folder = Path(folder); land = O.mask; nland = int(land.sum())
    try:
        A = pd.read_csv(folder / "area_summary.csv", dtype={"valid_start": str, "valid_end": str})
    except OSError as e:
        return [f"area_summary.csv를 읽을 수 없다: {e}"], warns
    need = len(REGIONS) * sum(len(LEADS[k.split('_')[1]]) for k in sel)
    if len(A) != need or A.duplicated(["product", "lead", "region"]).any(): errors.append(f"영역 요약은 중복 없이 {need}줄이어야 한다 (현재 {len(A)}줄)")
    A = A.drop_duplicates(["product", "lead", "region"]).set_index(["product", "lead", "region"])
    south, north = (np.zeros(land.shape, "int8") for _ in range(2)); south[land] = O.regions["south"]; north[land] = O.regions["north"]
    for product, s in sel.items():
        var, scale = product.split("_"); leads = LEADS[scale]; L = len(leads); err = lambda m: errors.append(f"{product}: {m}")
        path = folder / f"final_{product}_{init}.nc"
        if not path.is_file(): err("파일이 없다"); continue
        with xr.open_dataset(path) as d: d = d.load()
        if str(d.attrs.get("init")) != str(init) or d["lead"].values.tolist() != leads: err("발행일 또는 리드 좌표가 다르다"); continue
        ids = d["member"].values
        if len(set(ids.tolist())) != len(ids) or len(ids) != int(d.attrs["member_count"]): err("멤버 번호가 겹치거나 멤버 수가 속성과 다르다")
        if list(zip(d["valid_start"].values.astype(str), d["valid_end"].values.astype(str))) != expected_dates(init, scale): err("목표 기간이 발행일·리드와 맞지 않는다")
        if not (np.allclose(d["latitude"].values, O.lat2d[:, 0]) and np.allclose(d["longitude"].values, O.lon2d[0])): err("위경도가 관측 파일과 다르다")
        for k, ref in (("land_mask", land.astype("int8")), ("land_mask_south", south), ("land_mask_north", north)):
            if not np.array_equal(d[k].values, ref): err(f"{k}가 관측 파일과 다르다")
        try:
            w = lead_weights(weights, product, init, leads) if s["mix"] else np.zeros(L)
        except IssueError as e:
            err(str(e)); continue
        if not np.array_equal(d["mix_weight"].values, w): err("저장된 혼합 가중이 가중 표와 다르다")
        x4 = d["corrected_members"].transpose("member", "lead", "latitude", "longitude").values; x = x4[..., land]
        fields = ["ens_mean", "anomaly", "departure", "clim_mean", "clim_p33", "clim_p66"] + [f"prob_{k}{t}" for t in ("", "_members", "_clim") for k in CATS]
        und = d["quality_flag"].values[:, land] > 0
        if not np.isfinite(x).all(): err(f"육상 격자의 보정 멤버 결측 {int((~np.isfinite(x)).sum())}개")
        if not np.isnan(x4[..., ~land]).all(): err("마스크 밖에 보정 멤버 값이 있다")
        for k in fields + ["quantiles"]:
            v = d[k].values; inside = v[..., land]; ok = np.isfinite(inside) | (und if k == "anomaly" else False)
            if not ok.all(): err(f"{k}: 육상 결측 {int((~ok).sum())}개")
            if not np.isnan(v[..., ~land]).all(): err(f"{k}: 마스크 밖에 값이 있다")
        if var == "prcp" and np.nanmin(x) < 0: err("음의 강수가 있다")
        P = {t: np.stack([d[f"prob_{k}{t}"].values[:, land].astype(float) for k in CATS]) for t in ("", "_members", "_clim")}
        if not np.isfinite(P[""]).all(): continue
        for t, p in P.items():
            if p.min() < -1e-7 or p.max() > 1 + 1e-7 or np.abs(p.sum(0) - 1).max() > 1e-6: err(f"prob_*{t}: 확률이 0~1을 벗어나거나 합이 1이 아니다")
        if np.abs(P[""] - ((1 - w)[None, :, None] * P["_members"] + w[None, :, None] * P["_clim"])).max() > 1e-6: err("최종 확률이 혼합식과 다르다")
        q = d["quantiles"].values[..., land]
        if (np.diff(q, axis=0) < -1e-6).any(): err("분위수 순서가 P10 <= P33 <= P50 <= P66 <= P90이 아니다")
        # 멤버에서 다시 계산한다
        lo, hi, cm = (d[k].values[:, land].astype(float) for k in ("clim_p33", "clim_p66", "clim_mean"))
        for l, lead in enumerate(leads):
            c0, _ = O.clim(var, scale, pd.Timestamp(d["valid_start"].values[l]), pd.Timestamp(d["valid_end"].values[l]))
            tol = 2e-4 if var == "prcp" else 2e-5
            again = {"ens_mean": x[:, l].mean(0), "clim_mean": c0.mean(0), "clim_p33": np.quantile(c0, 1 / 3, axis=0), "clim_p66": np.quantile(c0, 2 / 3, axis=0),
                     "departure": x[:, l].mean(0) - c0.mean(0)}
            for k, v in again.items():
                if np.abs(v - d[k].values[l][land]).max() > tol: err(f"{lead} {k}: 다시 계산한 값과 다르다")
            if np.abs(np.quantile(x[:, l], QLEVELS, axis=0) - q[:, l]).max() > tol: err(f"{lead} quantiles: 다시 계산한 값과 다르다")
            if np.abs(tercile(x[:, l], np.quantile(c0, 1 / 3, axis=0), np.quantile(c0, 2 / 3, axis=0)) - P["_members"][:, l]).max() > 1e-6: err(f"{lead} 멤버 확률: 다시 계산한 값과 다르다")
            if np.abs(tercile(c0, np.quantile(c0, 1 / 3, axis=0), np.quantile(c0, 2 / 3, axis=0)) - P["_clim"][:, l]).max() > 1e-6: err(f"{lead} 평년 확률: 다시 계산한 값과 다르다")
            extra = dict(grid=P[""][:, l], fallback=d["fallback_flag"].values[l][land], quality=und[l], diff=float(d.attrs["max_abs_diff_between_implementations"]))
            for row in area_rows(product, lead, ("", ""), x[:, l], c0, w[l], O, extra):
                key = (product, lead, row["region"])
                if key not in A.index: err(f"{lead} {row['region']}: 영역 요약에 줄이 없다"); continue
                got = A.loc[key]
                for k in ["ens_mean", "clim_mean", "departure", "clim_p33", "clim_p66", "spread_ratio"] + QNAMES + [f"prob_{c}{t}" for t in ("", "_members") for c in CATS] + [f"grid_prob_{c}" for c in CATS]:
                    if not np.isfinite(got[k]) or abs(float(got[k]) - row[k]) > 1e-5 + 1e-6 * abs(row[k]): err(f"{lead} {row['region']} {k}: 영역 요약이 다시 계산한 값과 다르다")
                if abs(sum(float(got[f"prob_{c}"]) for c in CATS) - 1) > 1e-5: err(f"{lead} {row['region']}: 영역 확률의 합이 1이 아니다")
                if row["spread_warning"]: warns.append(f"{product} {lead} {row['region']}: 영역평균 앙상블 표준편차가 평년 표준편차의 {row['spread_ratio']:.3f}배 (기준 {SPREAD_WARN})")
    return errors, warns


def issue(init, weights_path=None, out_root=None, log=print):
    """최종 설정으로 한 발행분을 만들고 검사한 뒤 발행 폴더에 넣는다. 실패하면 IssueError. 반환: 발행 폴더."""
    init = str(init)
    if not (len(init) == 8 and init.isdigit()): raise IssueError("발행일은 YYYYMMDD여야 한다")
    try:
        monday = date(int(init[:4]), int(init[4:6]), int(init[6:])).weekday() == 0
    except ValueError:
        raise IssueError("발행일이 달력에 없는 날짜다") from None
    if not monday: raise IssueError("발행일은 월요일이어야 한다")
    weights_path = Path(weights_path or FS / "results/mix_weights.csv"); out_root = Path(out_root or FS / "output")
    try:
        sel = selection(); weights = pd.read_csv(weights_path)
    except (OSError, ValueError, KeyError) as e:
        raise IssueError(f"설정 또는 혼합 가중 표를 읽을 수 없다: {e}") from None
    for product, s in sel.items():       # 가중은 무거운 계산 전에 모두 검증한다
        if s["mix"]: lead_weights(weights, product, init, LEADS[product.split("_")[1]])
    sc = scorer(); O = sc.Obs(); stage = out_root / f".staging_{init}"
    if stage.exists(): shutil.rmtree(stage)
    stage.mkdir(parents=True)
    try:
        rows, products = [], {}
        for product, s in sel.items():
            D, r, info = build(init, product, s, O, sc, weights); rows += r; products[product] = info
            enc = {k: {"zlib": True, "complevel": 4} for k in D.data_vars if D[k].dtype.kind in "fi" and D[k].ndim >= 2}
            D.to_netcdf(stage / f"final_{product}_{init}.nc", encoding=enc)
            log(product, s["sets"], f"멤버 {info['members']}개, 구현 간 최대 차이 {info['max_abs_diff_between_implementations']:.2e}")
        pd.DataFrame(rows).to_csv(stage / "area_summary.csv", index=False, float_format="%.8g")
        errors, warns = check_folder(stage, init, O, sel, weights)
        if errors: raise IssueError(f"발행 전 검사 실패 {len(errors)}건: " + " / ".join(errors[:12]) + (" ..." if len(errors) > 12 else ""))
        manifest = dict(init=init, created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        status="research output; operational handoff pending independent verification",
                        config={"final_method.yaml": sha256(FS / "config/final_method.yaml"), "evaluation_rule.yaml": sha256(FS / "config/evaluation_rule.yaml"),
                                "selection": {k: dict(training_years=v["years"], clim_mix=v["mix"], sets=v["sets"]) for k, v in sel.items()},
                                "method": "M1", "window_k": 0, "cumulative": False},
                        code={c: sha256(FS / c) for c in CODE},
                        observations=dict(file=str(sc.OBSF.resolve().relative_to(ROOT.resolve())), sha256=sha256(sc.OBSF), first_day=str(O.time[0].date()), last_day=str(O.time[-1].date()),
                                          days=int(O.n), land_cells=int(O.mask.sum()), land_mask_sha256=hashlib.sha256(O.mask.astype("int8").tobytes()).hexdigest()),
                        mix_weights=dict(file=str(weights_path), sha256=sha256(weights_path)), products=products,
                        qc=dict(passed=True, checks="docs/implementation_plan.md §8.3 QC invariants (product.check_folder)", warnings=warns),
                        outputs={p.name: sha256(p) for p in sorted(stage.iterdir())})
        (stage / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    final = out_root / init
    if final.exists(): shutil.rmtree(final)
    stage.rename(final)
    for wmsg in warns: log("경고:", wmsg)
    log(f"{init}: 4개 상품, 영역 요약 {len(rows)}줄, 검사 통과 (경고 {len(warns)}건) -> {final}")
    return final
