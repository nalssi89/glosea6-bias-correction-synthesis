"""세 구현의 운영 명령(ocp-correct)으로 발행분의 보정 멤버를 만든다.

  <model>_m1 : 세 구현 공통 기준 (M1, k=0, 학습 1993-2016)
  <model>_op : 각 구현의 운영 설정 (gpt_op는 gpt/results/operational에 이미 있는 산출을 그대로 쓴다)
  claude_30    : Claude 기준 설정에 30년 학습을 쓴 것 (hcst_years: all). GPT·Gemini 운영(30년)과 대조한다.
  claude_k1_30 : Claude 운영 설정(강수 주별 k=1)에 30년 학습을 더한 것

Gemini 운영 명령은 설정의 use_cumulative를 읽지 않는다. gemini_op는 고정 적합이다. 누적 학습은 01b_cumulative.py가 따로 계산한다.
구현 디렉토리의 파일은 바꾸지 않는다. 산출은 final_synthesis/work/members/<set>/<init>/ 에 쓴다.

사용 (프로젝트 루트에서):  python final_synthesis/src/01_run_models.py [묶음 ...] [--init YYYYMMDD ...]
먼저 Glosea6/GLOSEA6_KOREA_GRID_t15m_prcp_*.tar.gz 를 final_synthesis/work/archive 에 푼다.

재사용과 실패 처리
- 이미 있는 산출은 실행 기록(.run_stamp.json)의 설정 해시, 관측 해시, 입력 해시가 지금과 같고, 파일 네 개를 열어
  발행일·리드 수·육상 격자의 유한값을 확인했을 때만 다시 쓴다. 하나라도 다르면 그 발행분을 다시 계산한다.
- 입력 해시는 그 구현의 입력 저장소에서 당회와 직전 2회 발행분 파일의 내용이다 (k=1 설정은 직전 발행분도 읽는다).
- 실패한 작업이 하나라도 있으면 종료 코드 1로 끝난다. 다음 단계(02_score.py)로 넘어가지 않는다.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import xarray as xr

ROOT = Path.cwd(); FS = ROOT / "final_synthesis"; ARCH = FS / "work/archive"
OBS = ROOT / "ERA5_ASOS/korea_era5_asos66_daily_1991_2026.nc"
SETS = {"claude_m1": ("claude", "data/interim/model"), "claude_op": ("claude", "data/interim/model"),
        "gpt_m1": ("gpt", "data/interim"), "claude_k1_30": ("claude", "data/interim/model"), "claude_30": ("claude", "data/interim/model"), "gemini_m1": ("gemini", str(ARCH)), "gemini_op": ("gemini", str(ARCH))}
FILES = ["ocp_t2m_week", "ocp_t2m_mon", "ocp_prcp_week", "ocp_prcp_mon"]
PRIOR = 2                      # 입력 해시에 넣는 직전 발행분 수
LOCK = threading.Lock(); CACHE = {}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()


def store_files(store):
    """입력 저장소의 파일을 발행일별로 나눈다 (경로에 YYYYMMDD가 들어 있는 파일)."""
    with LOCK:
        if store not in CACHE:
            by = {}
            for p in sorted(Path(store).rglob("*")):
                if not p.is_file(): continue
                for part in p.relative_to(store).parts:
                    if len(part) >= 8 and part[:8].isdigit(): by.setdefault(part[:8], []).append(p); break
            CACHE[store] = (by, {})
        return CACHE[store]


def input_hash(store, init, inits):
    by, done = store_files(store); h = hashlib.sha256()
    if init not in inits: return None                   # 당회 입력이 없다
    i = inits.index(init)
    for d in inits[max(0, i - PRIOR):i + 1]:
        with LOCK:
            if d not in done:
                g = hashlib.sha256()
                for p in by.get(d, []): g.update(str(p.relative_to(store)).encode()); g.update(sha(p).encode())
                done[d] = (len(by.get(d, [])), g.hexdigest())
            n, x = done[d]
        if d == init and n == 0: return None            # 당회 입력이 없다
        h.update(f"{d}:{n}:{x}".encode())
    return h.hexdigest()


def valid_outputs(out, init):
    """산출 파일 네 개의 내부를 확인한다: 발행일, 리드 수, 육상 격자에서 유한한 보정 멤버."""
    for f in FILES:
        p = out / f"{f}_{init}.nc"
        if not p.is_file(): return f"{p.name} 없음"
        try:
            with LOCK, xr.open_dataset(p) as d:
                x = d["corrected_members"].transpose("member", "lead", "latitude", "longitude").values[..., d["land_mask"].values > 0]
                if str(d.attrs.get("init", init)) != init: return f"{p.name}: 발행일 속성이 {d.attrs.get('init')}"
        except Exception as e:      # 깨진 파일도 다시 계산한다
            return f"{p.name}: 열 수 없음 ({type(e).__name__})"
        x = x[~np.isnan(x).all((1, 2))]
        if x.shape[0] < 2 or x.shape[1] != (8 if f.endswith("week") else 3): return f"{p.name}: 멤버 {x.shape[0]}개, 리드 {x.shape[1]}개"
        if not np.isfinite(x).all(): return f"{p.name}: 육상 격자에 결측"
    return None


def run(job):
    name, init = job; model, arch = SETS[name]; out = FS / "work/members" / name / init
    cfg = FS / "config/models" / f"{name}.yaml"; store = arch if Path(arch).is_absolute() else str(ROOT / model / arch)
    stamp = dict(set=name, init=init, config_sha256=sha(cfg), obs_sha256=OBS_SHA, input_sha256=input_hash(store, init, STORE_INITS[store]))
    if stamp["input_sha256"] is None: return (name, init, f"입력 저장소 {store}에 {init} 자료가 없다")
    sf = out / ".run_stamp.json"
    if sf.is_file():
        try:
            same = json.loads(sf.read_text()) == stamp
        except ValueError:
            same = False
        if same and valid_outputs(out, init) is None: return None
    sf.unlink(missing_ok=True)
    r = subprocess.run([".venv/bin/ocp-correct", "--init", init, "--archive", arch, "--obs", str(OBS),
                        "--config", str(cfg), "--out", str(out)], cwd=ROOT / model, capture_output=True, text=True)
    if r.returncode != 0: return (name, init, f"ocp-correct 종료 코드 {r.returncode}: " + (r.stderr or r.stdout)[-300:])
    bad = valid_outputs(out, init)
    if bad: return (name, init, bad)
    sf.write_text(json.dumps(stamp, indent=1) + "\n")
    return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="세 구현의 운영 명령으로 보정 멤버를 만든다")
    ap.add_argument("sets", nargs="*", help=f"묶음 이름 (기본: 전부). {', '.join(SETS)}")
    ap.add_argument("--init", nargs="+", help="발행일 YYYYMMDD (기본: work/archive에 있는 전부)")
    a = ap.parse_args()
    unknown = [s for s in a.sets if s not in SETS]
    if unknown: sys.exit(f"모르는 묶음: {unknown}")
    if not (ARCH / "t15m/NATIVE").is_dir(): sys.exit(f"{ARCH}에 원자료가 없다. Glosea6의 tar.gz를 먼저 푼다")
    have = sorted(p.name for p in (ARCH / "t15m/NATIVE").iterdir() if p.name.isdigit())
    inits = sorted(a.init) if a.init else have
    absent = [i for i in inits if i not in have]
    if absent: sys.exit(f"work/archive에 없는 발행일: {absent}")
    OBS_SHA = sha(OBS)
    STORE_INITS = {}
    for name in (a.sets or SETS):
        model, arch = SETS[name]; store = arch if Path(arch).is_absolute() else str(ROOT / model / arch)
        STORE_INITS.setdefault(store, sorted(store_files(store)[0]))
    jobs = [(s, i) for s in (a.sets or SETS) for i in inits]
    with ThreadPoolExecutor(8) as ex: fails = [f for f in ex.map(run, jobs) if f]
    for s in (a.sets or SETS): print(s, len(list((FS / "work/members" / s).glob("*/ocp_*.nc"))), "files")
    print(len(inits), "inits;", len(jobs), "jobs;", len(fails), "failures")
    for f in fails[:20]: print("실패:", *f)
    if fails: sys.exit(1)
