"""M1 보정량(기온 δ = ō − h̄, 강수 r = ō / h̄)을 발행분·리드마다 계산해 요약한다. 13_m1_report.py가 읽는다.

사용 (프로젝트 루트에서):  gemini/.venv/bin/python final_synthesis/src/12_m1_fields.py
입력: Gemini G1 큐브(gemini/data/interim/cubes), periods.parquet, ERA5 관측 (src/ext/data.py와 같은 경로)
출력: final_synthesis/results/m1_fields.csv
학습 연수는 최종 설정을 따른다: 주별은 30년 과거재현이 있으면 1993–2022, 없으면 1993–2016. 월별은 항상 1993–2016.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ext.data import ProductData  # noqa: E402
from ext.methods import PRCP_MIN, m1_fit  # noqa: E402
from synth import FS, LEADS  # noqa: E402


def wq(v, w, q):
    """격자 면적 가중 분위수."""
    o = np.argsort(v); c = np.cumsum(w[o]) - w[o] / 2
    return float(np.interp(q, c / w.sum(), v[o]))


def main():
    rows = []
    for var, scale in [("t15m", "week"), ("t15m", "mon"), ("prcp", "week"), ("prcp", "mon")]:
        P = ProductData(var, scale); O = P.O; w = P.w
        for init in P.inits:
            H, o, years = P.hindcast(init)
            for l, lead in enumerate(LEADS[scale]):
                h = H[:, :, l]; c = m1_fit(h, o[:, l], var)
                hm = h.mean((0, 1)); om = o[:, l].mean(0)
                vs, _ = P.pf[(init, l)]
                r = dict(product=f"{var}_{scale}", init=init, lead=lead, month=pd.Timestamp(vs).month, regime=P.regime[init],
                         years=len(years), n_hcst=h.shape[1], low_cells=int((hm < PRCP_MIN).sum()) if var == "prcp" else 0)
                for reg, m in O.regions.items():
                    m = np.asarray(m, bool); a = w[m] / w[m].sum()
                    r[f"corr_{reg}"] = float(c[m] @ a); r[f"hm_{reg}"] = float(hm[m] @ a); r[f"om_{reg}"] = float(om[m] @ a)
                r.update(corr_p05=wq(c, w, 0.05), corr_p50=wq(c, w, 0.5), corr_p95=wq(c, w, 0.95),
                         corr_min=float(c.min()), corr_max=float(c.max()))
                rows.append(r)
        print(var, scale, len(P.inits), "발행분")
    out = FS / "results/m1_fields.csv"
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.5g")
    print(out, len(rows))


if __name__ == "__main__":
    main()
