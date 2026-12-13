"""Cache remaining fast per-case Exp B parquets (M2, M3, M4, M6 QDM, M7, M8_cemos) for full lead/season/year dashboard."""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ocp.pipeline.datastore import OCPDataStore
from ocp.pipeline.runner import MethodSpec, evaluate_exp_b


def _run_chunk(var: str, scale: str, specs: list[MethodSpec], inits_chunk: list[str], mm_params: dict) -> dict[str, pd.DataFrame]:
    ds = OCPDataStore()
    return evaluate_exp_b(
        ds, var, scale, specs,
        inits=inits_chunk, max_hcst_year=2016, allow_cross_20260511=True,
        matching_params=mm_params,
    )["scores"]


def main() -> None:
    t0 = time.perf_counter()
    ds = OCPDataStore()
    sdir = ds.paths["scores_dir"]
    cache_dir = sdir / "exp_b_by_method"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Reuse already-computed exact Stage 2 Exp B parquets where identical
    reuse_map = {
        "t15m_week": {"M0": "M0_raw", "M1": "M1_k0", "M5": "M5_fair", "M8": "PRIMARY", "M7": "BACKUP_expl"},
        "t15m_mon":  {"M0": "M0_raw", "M1": "M1_k0", "M5": "M5_fair", "M7": "PRIMARY", "M8": "BACKUP_expl"},
        "prcp_week": {"M0": "M0_raw", "M1": "M1_k0", "M5": "M5_fair", "M4": "PRIMARY", "M3": "BACKUP_expl"},
        "prcp_mon":  {"M0": "M0_raw", "M1": "M1_k0", "M5": "M5_fair", "M2": "PRIMARY", "M8": "BACKUP_expl"},
    }
    for tag, mp in reuse_map.items():
        for mcode, src_name in mp.items():
            shutil.copy2(sdir / f"exp_b_{tag}_{src_name}.parquet", cache_dir / f"{tag}_{mcode}.parquet")

    # 2. Compute only the missing fast specs (M2, M3, M4, M6 QDM, M7, M8_cemos) in parallel across 8 cores
    missing_specs = {
        ("t15m", "week"): [
            MethodSpec("M2", "M2", trend="none", window_k=0, spatial_pooling="gridwise"),
            MethodSpec("M3", "M3", trend="none", window_k=2, spatial_pooling="regional_all"),
            MethodSpec("M4", "M4", trend="none", window_k=0, spatial_pooling="gridwise"),
            MethodSpec("M6", "M6", trend="none", window_k=0, spatial_pooling="gridwise"),
        ],
        ("t15m", "mon"): [
            MethodSpec("M2", "M2", trend="none", window_k=0, spatial_pooling="gridwise"),
            MethodSpec("M3", "M3", trend="none", window_k=2, spatial_pooling="regional_all"),
            MethodSpec("M4", "M4", trend="none", window_k=0, spatial_pooling="gridwise"),
            MethodSpec("M6", "M6", trend="none", window_k=0, spatial_pooling="gridwise"),
        ],
        ("prcp", "week"): [
            MethodSpec("M2", "M2", window_k=0, spatial_pooling="gridwise", extra_kwargs={"prcp_transform": "sqrt"}),
            MethodSpec("M6", "M6", window_k=0, spatial_pooling="gridwise", dequantize=True),
            MethodSpec("M7", "M7", window_k=0, spatial_pooling="regional_all", coeff_window="trailing_52w", extra_kwargs={"variant": "reg_residual", "prcp_transform": "sqrt"}),
            MethodSpec("M8", "M8", window_k=0, spatial_pooling="regional_all", extra_kwargs={"prcp_family": "censored_normal"}),
        ],
        ("prcp", "mon"): [
            MethodSpec("M3", "M3", window_k=2, spatial_pooling="regional_all", dequantize=False),
            MethodSpec("M4", "M4", window_k=2, spatial_pooling="regional_all", dequantize=True),
            MethodSpec("M6", "M6", window_k=0, spatial_pooling="gridwise", dequantize=True),
            MethodSpec("M7", "M7", window_k=0, spatial_pooling="regional_all", coeff_window="trailing_52w", extra_kwargs={"variant": "reg_residual", "prcp_transform": "sqrt"}),
            MethodSpec("M8_cemos", "M8", window_k=0, spatial_pooling="regional_all", extra_kwargs={"prcp_family": "censored_normal"}),
        ],
    }

    chunks = [list(c) for c in np.array_split(ds.all_inits, 8) if len(c) > 0]
    for (var, scale), specs in missing_specs.items():
        tag = f"{var}_{scale}"
        t1 = time.perf_counter()
        mm_params = ds.compute_causal_matching_params(var, scale, allow_cross_20260511=True)
        parts = Parallel(n_jobs=len(chunks), prefer="processes")(
            delayed(_run_chunk)(var, scale, specs, ch, mm_params) for ch in chunks
        )
        for sp in specs:
            df = pd.concat([p[sp.name] for p in parts], ignore_index=True)
            df.to_parquet(cache_dir / f"{tag}_{sp.name}.parquet", index=False)
        print(f"  Cached {tag}: {[s.name for s in specs]} in {time.perf_counter() - t1:.1f}s")

    print(f"[DONE] Cached all M0–M8 per-case Exp B parquets in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
