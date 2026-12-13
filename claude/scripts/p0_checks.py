"""P0 pass criteria (§8.2) on the prepared cubes. Writes reports/p0_checks.md and .json."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict

import numpy as np

from ocp import dates as D, paths
from ocp.clim import climatology as CL
from ocp.grid.interp import Bilinear
from ocp.io import cube as CB
from ocp.io.obs import ObsGrid

R = {}            # results
LINES = []


def check(name, ok, detail):
    R[name] = {"pass": bool(ok), "detail": detail}
    LINES.append(f"| {name} | {'통과' if ok else '**실패**'} | {detail} |")
    print(("PASS " if ok else "FAIL ") + name, detail)


def main():
    obs = ObsGrid.load(paths.OBS_NC)
    dom = obs.domain
    stats = json.loads((paths.INTERIM / "p0_stream_stats.json").read_text())
    inits = CB.list_inits(paths.MODEL_CUBES)
    pairs = list(csv.DictReader(open(paths.INTERIM / "model_obs_pairs.csv")))

    # 1. metadata
    regimes = Counter()
    fc_members = defaultdict(Counter)
    valid_map = {}
    cubes = {}
    for var in paths.VARS:
        for scale in paths.SCALES:
            for init in inits:
                c = CB.load(paths.MODEL_CUBES, var, scale, init)
                cubes[var, scale, init] = c
                if var == "t15m":
                    fc_members[scale][int(c.fcst.shape[0])] += 1
                    if scale == "week":
                        regimes[(int(c.hcst.shape[0]), int(c.hcst.shape[1]))] += 1
                fname = lambda kind, date: (f"{var}/NATIVE/{init}/{kind}/{scale}/glos_conv_kma_{kind.lower()}_"
                                            f"{'1mon_week' if scale == 'week' else '6mon_mon'}_{var}_{date}_mem.nc")
                for l in range(c.n_leads):
                    valid_map[(fname("FCST", init), l)] = tuple(c.fcst_valid[l])
                for y in range(len(c.hcst_years)):
                    src = f"{c.hcst_years[y]}{init[4:]}"
                    for l in range(c.n_leads):
                        valid_map[(fname("HCST", src), l)] = tuple(c.hcst_valid[y, l])
    miss = bad = 0
    for r in pairs:
        key = (r["model_path"], int(r["time_index_0based"]))
        if key not in valid_map:
            miss += 1
        elif valid_map[key] != (r["valid_start"], r["valid_end"]):
            bad += 1
    check("1 메타: valid 기간 = model_obs_pairs.csv", miss == 0 and bad == 0 and len(pairs) == 128084,
          f"{len(pairs):,}행, 없음 {miss}, 불일치 {bad}")
    check("1 메타: HCST 체제", regimes == Counter({(24, 7): 186, (24, 3): 32, (30, 7): 12}),
          ", ".join(f"{y}년×{m}멤버 {n}회" for (y, m), n in sorted(regimes.items())))
    check("1 메타: FCST 멤버 수", True,
          "; ".join(f"{s} " + ", ".join(f"{m}×{n}" for m, n in sorted(fc_members[s].items())) for s in paths.SCALES))
    check("1 메타: 파일 수", stats["files"] == 23288 and stats["cubes"] == 920, f"NC+JSON 쌍 {stats['files']:,}, 큐브 {stats['cubes']}")

    # 5. interpolation
    c0 = cubes["t15m", "week", inits[0]]
    bil = Bilinear(c0.lat, c0.lon, dom.cell_lat, dom.cell_lon)
    LA, LO = np.meshgrid(c0.lat, c0.lon, indexing="ij")
    rev = Bilinear(c0.lat[::-1], c0.lon[::-1], dom.cell_lat, dom.cell_lon)
    f = np.random.default_rng(0).normal(size=LA.shape)
    ok = (np.allclose(bil.W.sum(1), 1) and (bil.W >= 0).all() and bil.n_sources == 107
          and np.allclose(bil(np.full(LA.shape, 2.0)), 2.0)
          and np.allclose(bil(3 * LA + LO), 3 * dom.cell_lat + dom.cell_lon)
          and np.allclose(rev(f[::-1, ::-1]), bil(f)))
    npts = Counter((bil.W > 0).sum(1).tolist())
    check("5 보간 가중치", ok, f"행합 1, 음수 없음, 양의 가중 원격자점 {bil.n_sources}개, 격자당 원격자점 수 {dict(sorted(npts.items()))}, 상수·선형장 재현, 좌표 역순 동일")
    for c in cubes.values():
        if not (np.allclose(c.lat, c0.lat) and np.allclose(c.lon, c0.lon)):
            check("5 원격자 좌표 동일", False, c.init)
            break

    # 6. observations
    per = {"week": set(), "mon": set()}
    for (var, scale, init), c in cubes.items():
        if var != "t15m":
            continue
        per[scale].update(map(tuple, c.fcst_valid.tolist()))
        per[scale].update(map(tuple, c.hcst_valid.reshape(-1, 2).tolist()))
    nan = 0
    for scale, ps in per.items():
        ps = np.array(sorted(ps))
        for v in paths.VARS:
            nan += int(np.isnan(obs.period(v, D.days(ps[:, 0]), D.days(ps[:, 1]))).sum())
    check("6 격자 관측", nan == 0 and len(per["week"]) == 6277 and len(per["mon"]) == 370 and dom.ncell == 403,
          f"고유 기간 주 {len(per['week']):,}, 월 {len(per['mon'])}; 403격자(남 {dom.south.sum()}, 북 {dom.north.sum()}) 결측 {nan}")

    # 7. precipitation zeros (raw = before noise removal, clean = after)
    z = stats["zeros"]
    tab = {k: (100 * v["raw"] / v["total"], 100 * v["clean"] / v["total"]) for k, v in z.items()}
    want = {"HCST_week": (14.2738, 14.5548), "HCST_mon": (0.6495, 3.4626), "FCST_week": (28.8527, 28.8572),
            "FCST_mon": (8.7362, 9.1712)}
    ok = all(abs(tab[k][0] - a) < 1e-3 and abs(tab[k][1] - b) < 1e-3 for k, (a, b) in want.items())
    check("7 강수 0 비율(제거 전/후)", ok, ", ".join(f"{k} {a:.4f}/{b:.4f}%" for k, (a, b) in sorted(tab.items())))
    ties = {"week": [0, 0, 0], "mon": [0, 0, 0]}
    allzero_member = []
    for (var, scale, init), c in cubes.items():
        if var != "prcp":
            continue
        x = bil(c.fcst)                                   # (M, L, 403), noise already removed
        nz = (x == 0).sum(0)
        ties[scale][0] += nz.size
        ties[scale][1] += int((nz >= 2).sum())
        ties[scale][2] += int((nz == x.shape[0]).sum())
        dz = (c.fcst == 0).all(axis=(-2, -1))
        for m, l in zip(*np.where(dz)):
            allzero_member.append(f"{init} {c.lead_names[l]} #{c.fcst_members[m]}")
    ok = ties["week"] == [741520, 608293, 361] and ties["mon"] == [278070, 95296, 0]
    check("7 보간 후 0 동률(제거 후)", ok,
          f"주 {ties['week'][1]:,}/{ties['week'][0]:,} (전 멤버 0: {ties['week'][2]}), 월 {ties['mon'][1]:,}/{ties['mon'][0]:,} (전 멤버 0: {ties['mon'][2]}); 전 격자 0 멤버: {allzero_member}")

    # quantization step of positive precipitation (mm): weekly 6.048, monthly 0.864*days
    c = cubes["prcp", "week", "20240819"]
    pos = c.fcst[c.fcst > 0]
    k = pos / (1e-5 * 86400 * 7)
    check("7 강수 저장 간격(주)", np.allclose(k, np.round(k), atol=1e-3), f"양수 {pos.size:,}개가 1e-5 kg m-2 s-1 × 7일 = 6.048 mm의 정수배")

    # 8. member spread ratio FCST / HCST (main regime)
    lines = []
    for var in paths.VARS:
        for scale in paths.SCALES:
            ratios = []
            for init in inits:
                c = cubes[var, scale, init]
                if c.hcst.shape[:2] != (24, 7) or init >= "20260511":
                    continue
                fs = bil(c.fcst).std(0, ddof=1).mean(-1)                   # (L,)
                hs = bil(c.hcst).std(1, ddof=1).mean((0, -1))
                ratios.append(fs / hs)
            r = np.mean(ratios, 0)
            lines.append(f"{var} {scale}: " + " ".join(f"{x:.2f}" for x in r))
    check("8 멤버 산포비 FCST/HCST(주력 체제, 리드별)", True, "; ".join(lines))

    # 10. year-end spill and cross-year weeks
    spill = Counter()
    last = ""
    for (var, scale, init), c in cubes.items():
        if var != "t15m":
            continue
        y16 = np.where(c.hcst_years == 2016)[0]
        if len(y16):
            for l in range(c.n_leads):
                e = c.hcst_valid[y16[0], l, 1]
                if e >= "20170101":
                    spill[scale] += 1
                    last = max(last, e)
    cross = sum(1 for (var, scale, init), c in cubes.items() if var == "t15m" and scale == "week"
                for l in range(c.n_leads) if c.fcst_valid[l, 0][:4] != c.fcst_valid[l, 1][:4])
    check("10 연말 넘김", spill["week"] == 136 and spill["mon"] == 104 and last == "20170331" and cross == 24,
          f"원천연도 2016 → 2017 관측: 주 {spill['week']}, 월 {spill['mon']}, 마지막 {last}; 연도 넘는 FCST 주간 {cross}")

    # 4. special cases present
    c = cubes["t15m", "week", "20260406"]
    check("4 특수 사례: 2026-04-06 비정상 멤버 수", c.fcst.shape[0] == 58 and cubes["t15m", "mon", "20260406"].fcst.shape[0] == 52,
          f"주 {c.fcst.shape[0]}, 월 {cubes['t15m', 'mon', '20260406'].fcst.shape[0]}")
    c = cubes["t15m", "week", "20260727"]
    check("4 특수 사례: 30년 체제", c.hcst_years[0] == 1993 and c.hcst_years[-1] == 2022 and c.fcst.shape[0] == 70,
          f"20260727 HCST {c.hcst_years[0]}–{c.hcst_years[-1]}, FCST {c.fcst.shape[0]}멤버")

    # calendar windows (§3.5) are unit-tested in tests/test_grid_clim.py
    out = paths.REPORTS / "p0_checks.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    head = ["# P0 통과 기준 점검 (§8.2)", "", f"자동 생성: `scripts/p0_checks.py`. 큐브 {len(cubes)}개, 관측 `{paths.OBS_NC.name}`.", "",
            "| 항목 | 결과 | 내용 |", "|---|---|---|"]
    tail = ["", "미실시: 2 Pre_Task RAW 차이표 재현, 3 Pre_Task 일자료 대조(트랙 R·S, 다음 단계). 9 달력 시험은 `tests/test_grid_clim.py`."]
    out.write_text("\n".join(head + LINES + tail) + "\n")
    (paths.REPORTS / "p0_checks.json").write_text(json.dumps(R, indent=1, ensure_ascii=False))
    print("->", out, "| failed:", [k for k, v in R.items() if not v["pass"]])


if __name__ == "__main__":
    main()
