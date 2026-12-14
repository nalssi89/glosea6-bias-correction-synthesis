"""재검토 점검 4: (가) 삼분위 기준률 — 관측·M1·R1의 '높음/낮음' 빈도, (나) 2026-03-31 실예측 초기장 교체(KIM) 전후 평균 오차.
실행 (프로젝트 루트): gemini/.venv/bin/python final_synthesis/src/rethink/r4_diagnostics.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.cwd() / "final_synthesis/src"))
import synth as S

rows = []
for v, s in S.PRODUCTS:
    sel = S.selection()[f"{v}_{s}"]; c = np.load(S.CELLS / f"{sel['base']}_{v}_{s}.npz"); r = np.load(S.CELLS / f"ref_{v}_{s}.npz"); w = r["w"]
    j = S.LEADS[s].index(S.TOP[s]); cat = r["cat"][:, j]; ok = np.isfinite(cat)
    f = lambda x: float(np.sum(np.where(ok, x, 0) * w) / np.sum(ok * w))
    rows.append(dict(kind="base_rate", product=f"{v}_{s}", lead=S.TOP[s], obs_an=f(cat == 2), obs_bn=f(cat == 0),
                     m1_an=f(c["p_an"][:, j]), m1_bn=f(c["p_bn"][:, j]), r1_an=f(r["pc1_an"][:, j]), r1_bn=f(r["pc1_bn"][:, j]),
                     slope_an=S.reliability(c["p_an"][:, j], cat == 2, w), slope_bn=S.reliability(c["p_bn"][:, j], cat == 0, w)))
    a = np.load(S.CELLS / f"acc_final_{v}_{s}.npz"); e = ((a["fa"] - a["oa"]) * w).sum(-1) / w.sum()
    d = pd.to_datetime(a["init"].astype(str)); seas = (d.month >= 4) & (d.month <= 7)
    for jj, lead in enumerate(S.LEADS[s]):
        for y in range(2022, 2027):
            k = seas & (d.year == y)
            rows.append(dict(kind="apr_jul_err", product=f"{v}_{s}", lead=lead, year=y, n=int(k.sum()), err=float(e[k, jj].mean())))
out = pd.DataFrame(rows); out.to_csv(S.FS / "results/rethink/r4_diagnostics.csv", index=False)
print(out[out.kind == "base_rate"].round(2).to_string(index=False))
