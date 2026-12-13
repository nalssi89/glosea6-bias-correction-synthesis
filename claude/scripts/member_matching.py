"""§4.8 diagnostic without observations: FCST member spread / zero share after group averaging, compared
with HCST members of the same issue (main regime, 403 cells). Writes reports/member_matching.md."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ocp import paths
from ocp.grid.interp import Bilinear
from ocp.io import cube as CB
from ocp.io.obs import ObsGrid
from ocp.methods.matching import fcst_groups

NS = (1, 2, 3, 4, 5, 6, 8)


def main():
    dom = ObsGrid.load(paths.OBS_NC).domain
    inits = [i for i in CB.list_inits(paths.MODEL_CUBES) if "20221017" <= i < "20260511"]
    rows = []
    for var in paths.VARS:
        for scale in paths.SCALES:
            bil = None
            for init in inits[::2]:
                c = CB.load(paths.MODEL_CUBES, var, scale, init)
                bil = bil or Bilinear(c.lat, c.lon, dom.cell_lat, dom.cell_lon)
                h = np.maximum(bil(c.hcst), 0) if var == "prcp" else bil(c.hcst)
                f = np.maximum(bil(c.fcst), 0) if var == "prcp" else bil(c.fcst)
                hs = h.std(1, ddof=1).mean(0)                         # (L, C)
                hz = (h == 0).mean((0, 1))
                for n in NS:
                    g, _ = fcst_groups(f, c.fcst_members, n)
                    for l, name in enumerate(c.lead_names):
                        rows.append(dict(var=var, scale=scale, n=n, lead=name, init=init,
                                         ratio=float(g[:, l].std(0, ddof=1).mean() / hs[l].mean()),
                                         zero_f=float((g[:, l] == 0).mean()), zero_h=float(hz[l].mean())))
    df = pd.DataFrame(rows)
    df.to_csv(paths.RESULTS / "scores" / "member_matching.csv.gz", index=False, float_format="%.4g")
    lines = ["# 멤버 정합 진단 (§4.8, 관측 미사용)", "",
             "주력 체제 발행분의 절반(격주), 403격자. FCST 멤버를 번호 간격을 두고 n개씩 평균했을 때 멤버 간 표준편차 ÷ HCST 멤버 간 표준편차(1이면 정합)와 0 비율.", ""]
    for var in paths.VARS:
        for scale in paths.SCALES:
            d = df[(df["var"] == var) & (df.scale == scale)]
            t = d.groupby(["lead", "n"]).ratio.mean().unstack()
            lines += [f"## {var} {scale}: 표준편차비", "", "| 리드 | " + " | ".join(f"n={n}" for n in t.columns) + " |",
                      "|" + "---|" * (len(t.columns) + 1)]
            lines += [f"| {l} | " + " | ".join(f"{v:.2f}" for v in r) + " |" for l, r in t.iterrows()]
            best = (t - 1).abs().idxmin(axis=1)
            lines += ["", "표준편차비가 1에 가장 가까운 n: " + ", ".join(f"{l} {n}" for l, n in best.items()), ""]
            if var == "prcp":
                z = d.groupby(["lead", "n"]).zero_f.mean().unstack()
                zh = d.groupby("lead").zero_h.mean()
                lines += ["0 비율 (FCST 묶음 / HCST)", "", "| 리드 | HCST | " + " | ".join(f"n={n}" for n in z.columns) + " |",
                          "|" + "---|" * (len(z.columns) + 2)]
                lines += [f"| {l} | {zh[l]:.3f} | " + " | ".join(f"{v:.3f}" for v in r) + " |" for l, r in z.iterrows()]
                lines.append("")
    (paths.REPORTS / "member_matching.md").write_text("\n".join(lines) + "\n")
    print("-> reports/member_matching.md")


if __name__ == "__main__":
    main()
