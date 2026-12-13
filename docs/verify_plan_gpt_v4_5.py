"""Independent checks for implementation_plan.md v4.5. Run from the project root."""
import csv
import datetime as dt
import gzip
from math import erf
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import netCDF4 as nc
import numpy as np


def stream(pattern):
    path, = Path(".").glob(pattern)
    return tarfile.open(path, "r|gz", bufsize=1024 * 1024)


def date(s):
    return dt.date(int(s[:4]), int(s[4:6]), int(s[6:]))


def grid():
    with nc.Dataset(next(Path("ERA5_ASOS").glob("*.nc"))) as f:
        mask = np.asarray(f["land_mask"][:]) == 1
        south = np.asarray(f["land_mask_south"][:]) == 1
        north = np.asarray(f["land_mask_north"][:]) == 1
        assert (mask.sum(), south.sum(), north.sum()) == (403, 178, 225)
        assert np.array_equal(south | north, mask) and not (south & north).any()
        y, x = np.meshgrid(f["latitude"][:].data, f["longitude"][:].data, indexing="ij")
        y, x = y[mask], x[mask]
        assert (y < 34).sum() == 5
        obs = f["t2m"][:].filled(np.nan)[:, mask]
        assert np.isfinite(obs[:-2]).all()
        assert np.isfinite(f["tp"][:].filled(np.nan)[:-2, mask]).all()
        return y, x, obs


def interpolation(ds, y, x):
    def axes(u, key):
        v = ds[key][:].astype(float)
        hi = v.searchsorted(u)
        assert (hi > 0).all() and (hi < len(v)).all()
        f = (u - v[hi-1]) / (v[hi] - v[hi-1])
        return [(hi-1, 1-f), (hi, f)]

    weights = [(i, j, a*b) for i, a in axes(y, "lat_0") for j, b in axes(x, "lon_0")]
    assert np.allclose(sum(w for _, _, w in weights), 1)
    assert len(set.union(*(set(zip(i[w > 0], j[w > 0])) for i, j, w in weights))) == 107
    return weights


def inspect_grid():
    y, x, obs = grid()
    pairs = {}
    with stream("Glosea6/*PAIRS*.tar.gz") as tar:
        for item in tar:
            if item.name.endswith("model_obs_pairs.csv"):
                for r in csv.DictReader((line.decode() for line in tar.extractfile(item))):
                    key = (r["model_path"], int(r["time_index_0based"]))
                    assert key not in pairs
                    pairs[key] = (r["valid_start"], r["valid_end"], int(r["lead"]))
    print("pairs", len(pairs))
    weights = None
    fc = {}
    test_model = {}
    test_dates = {}
    spill = Counter()
    spill_init = set()
    spill_end = ""
    end_of_2020 = []
    init_counts = Counter()
    zeros = defaultdict(Counter)
    counts = {}
    periods = defaultdict(set)
    with stream("Glosea6/*prcp*.tar.gz") as tar:
        for item in tar:
            if not item.isfile():
                continue
            v, _, init, kind, scale, name = item.name.split("/")
            yr = int(name.split("_")[-2][:4])
            recent = init >= "20260511" and kind == "HCST" and v == "t15m"
            if name.endswith(".json"):
                meta = json.load(tar.extractfile(item))
                path = item.name[:-5]+".nc"
                counts[path] = meta["member_count"]
                if kind == "HCST" and v == "t15m" and scale == "week":
                    init_counts[init] += 1
                for j, r in enumerate(meta["logical_periods"]):
                    start, end, lead = r["valid_start"], r["valid_end"], r["original_lead"]
                    expected = pairs.pop((path, j))
                    assert expected == (start, end, lead)
                    key = ("W" if scale == "week" else "M") + f"{lead:02d}"
                    periods[scale].add((start, end))
                    if v != "t15m":
                        continue
                    if kind == "FCST":
                        fc[init, key] = (start, end, meta["member_count"])
                        if scale == "week" and start[:4] != end[:4]:
                            end_of_2020.append((init, key, start))
                    elif yr == 2016 and end >= "20170101":
                        spill[key] += 1
                        spill_init.add(init)
                        spill_end = max(spill_end, end)
                    if recent:
                        test_dates[init, key, yr] = (start, end)
                continue
            with nc.Dataset("model", memory=tar.extractfile(item).read()) as ds:
                ds.set_auto_mask(False)
                ids = [int(s.tobytes().split()[-1]) for s in ds["ensemble0_info"][:]]
                assert len(ids) == len(set(ids))
                counts[item.name, "nc"] = len(ids)
                if weights is None:
                    weights = interpolation(ds, y, x)
                val = ds[next(iter(ds.variables))][:]
                assert np.isfinite(val).all() and (abs(val) < 1e10).all()
                if recent:
                    av = val.mean(axis=0, dtype=float) - 273.15
                    out = sum(av[:, i, j] * w for i, j, w in weights)
                    for j, a in enumerate(out):
                        key = ("W" if scale == "week" else "M") + f"{j+1:02d}"
                        test_model[init, key, yr] = a
                if v == "prcp":
                    assert val.min() >= 0
                    stats = zeros[kind, scale]
                    stats.update(total=val.size, raw=int((val == 0).sum()), clean=int((val < 1e-8).sum()))
                    if kind == "FCST":
                        for tag, limit in (("raw", 0), ("clean", 1e-8)):
                            dry = (val == 0) if not limit else (val < limit)
                            num = np.logical_and.reduce([dry[:, :, i, j] | (w == 0) for i, j, w in weights]).sum(0)
                            stats[tag+"_tie"] += int((num >= 2).sum())
                            stats[tag+"_all"] += int((num == len(ids)).sum())
                            stats[tag+"_domain"] += int(dry.all(axis=(-2, -1)).sum())
    assert not pairs
    assert len(counts) == 2*23288 and all(counts[s, "nc"] == n for s, n in counts.items() if isinstance(s, str))
    print("archive", Counter(init_counts.values()), {k: len(v) for k, v in periods.items()})
    print("2016 spill", len(spill_init), spill, sum(spill.values()), spill_end, "normal year spill", len(end_of_2020), sorted(end_of_2020)[:2])
    for key, c in zeros.items():
        print(key, c, "raw/clean %", *(round(100*c[t]/c["total"], 4) for t in ("raw", "clean")))
    return fc, test_model, test_dates, y, obs

def normal_crps(mu, sd, y):
    z = (y-mu)/sd
    return sd*(z*np.vectorize(erf)(z/np.sqrt(2)) + np.sqrt(2/np.pi)*np.exp(-z*z/2) - 1/np.sqrt(np.pi))


def temperature_check(x, y, groups, ref, pred):
    """Infer the scoring convention of the pilot. No forecast observations used."""
    z = x.mean(-1)
    dqm = np.empty_like(x)
    reg = np.empty_like(y)
    years = np.arange(24)
    for j in years:
        idx = years != j
        t = years[idx] - years[idx].mean()
        u, v = z[:,idx], y[:,idx]
        sx, sy = u.std(1, ddof=1), v.std(1, ddof=1)
        dx = (u-u.mean(1,keepdims=True))/sx[:,None]
        dy = (v-v.mean(1,keepdims=True))/sy[:,None]
        r = (dx*dy).sum(1)/22
        for key in np.unique(groups):
            select = groups == key
            r[select] = r[select].mean()
        mu = v.mean(1) + r*sy*(z[:,j]-u.mean(1))/sx
        reg[:,j] = normal_crps(mu, sy*np.sqrt(1-r**2), y[:,j])
        bx, by = u@t/(t@t), v@t/(t@t)
        tx = u.mean(1,keepdims=True) + bx[:,None]*t
        ty = v.mean(1,keepdims=True) + by[:,None]*t
        ratio = (v-ty).std(1,ddof=1)/(x[:,idx,:]-tx[...,None]).std((1,2),ddof=1)
        tj = j-years[idx].mean()
        dqm[:,j,:] = (x[:,j,:]-(u.mean(1)+bx*tj)[:,None])*ratio[:,None]+(v.mean(1)+by*tj)[:,None]
    losses = np.array([crps(pred,y,True).mean(), crps(dqm,y,True).mean(), reg.mean()])
    norm = normal_crps(ref.mean(-1), ref.std(-1,ddof=1), y).mean()
    print("5.5 temperature M1 M5 M7 vs Gaussian", (1-losses/norm).round(5),
          "vs empirical", (1-losses/crps(ref,y,False).mean()).round(5))

LEADS = {"W01-02": ["W01","W02"], "W03-06": ["W03","W04","W05","W06"],
         "W07-08": ["W07","W08"], "M01-03": ["M01","M02","M03"]}


def pretask():
    model = defaultdict(lambda: defaultdict(list))
    obs = defaultdict(dict)
    with stream("Pre_Task/*.tar.gz") as tar:
        for item in tar:
            is_obs = item.name.endswith("asos_kma_period_reference.csv.gz")
            if not (is_obs or (item.isfile() and "/hcst_mapping/" in item.name)):
                continue
            with gzip.GzipFile(fileobj=tar.extractfile(item)) as f:
                next(f)
                for raw in f:
                    r = raw.decode().split(",")
                    init, lead = r[1], r[3]
                    if not ("20230102" <= init <= "20251229" or init >= "20260511") or (lead >= "M04" and lead.startswith("M")):
                        continue
                    if is_obs:
                        obs[init, lead, r[10]][int(r[6])] = float(r[11])
                    else:
                        model[init, lead, r[7]][int(r[9])].append(float(r[12]))
    return dict(model), dict(obs)


def crps(x, y, fair):
    m = x.shape[-1]
    distance = np.abs(x-y[..., None]).mean(-1)
    penalty = (np.sort(x, axis=-1) * (2*np.arange(m)+1-m)).sum(-1) / (m*(m-int(fair)))
    return distance-penalty


def precheck():
    model, obs = pretask()
    assert len(model) == (1727+187)*2
    for var in ("t15m", "prcp"):
        for group, leads in LEADS.items():
            keys = sorted(k for k in model if k[1] in leads and k[2]==var)
            def arrays(start, end, n):
                cases = [k for k in keys if start <= k[0] <= end]
                years = range(1993,1993+n)
                return (np.array([[model[k][y] for y in years] for k in cases]),
                        np.array([[obs[k][y] for y in years] for k in cases]))
            x, y = arrays("20230102", "20251229", 24)
            xbar = x.mean(-1)
            mu = (xbar.sum(-1, keepdims=True)-xbar)/23
            ref = np.stack([np.delete(y,j,axis=1) for j in range(24)],axis=1)
            clim = ref.mean(-1)
            pred = x+(clim-mu)[...,None] if var=="t15m" else x*(clim/mu)[...,None]
            for fair in (True,):
                loss = crps(pred,y,fair).mean()
                print("5.5",var,group,"fair" if fair else "empirical", "CRPSS vs empirical/fair",
                      *(round(1-loss/crps(ref,y,base).mean(),5) for base in (False,True)))
            if var == "t15m":
                groups = np.array([k[1] for k in keys if k[0] < "2026"])
                temperature_check(x,y,groups,ref,pred)
                x,y = arrays("20260511","20260831",30)
                xbar = x.mean(-1)
                change = lambda a: a[:,24:].mean()-a[:,:24].mean()
                pred = x[:,24:] + (y[:,:24].mean(-1)-xbar[:,:24].mean(-1))[:,None,None]
                ref = np.broadcast_to(y[:,None,:24], (len(y),6,24))
                print("5.6 temperature M1 vs Gaussian",round(1-crps(pred,y[:,24:],True).mean()/normal_crps(ref.mean(-1),ref.std(-1,ddof=1),y[:,24:]).mean(),5))
                print("5.6",group,len(x),"warming obs, model",round(change(y),5),round(change(xbar),5),
                      "M1 CRPSS fair/empirical vs empirical",
                      *(round(1-crps(pred,y[:,24:],fair).mean()/crps(ref,y[:,24:],False).mean(),5)
                        for fair in (True,False)))

def time_check(fc, model, valid, y, obs):
    w = np.cos(np.deg2rad(y))
    w /= w.sum()
    dates = sorted({i for i,k,yr in model})
    cal = [i for i in sorted({i for i,k in fc}) if i[:4] == "2024"][::4]
    print("Stage 1a",cal)
    for scale, lead, n in [("W","W03",3),("M","M01",5)]:
        m = Counter(v[2] for (_,k),v in fc.items() if k==lead)
        print(scale,m, "issues with remainder",sum(c for s,c in m.items() if s%n))
    for group, leads in LEADS.items():
        changes = []
        buckets = defaultdict(list)
        by_target = defaultdict(list)
        for (i,k,yr), a in model.items():
            if k not in leads:
                continue
            start,end = valid[i,k,yr]
            first = dt.date(1991,1,1)
            value = obs[(date(start)-first).days:(date(end)-first).days+1].mean(0,dtype=float)
            by_target[i,k].append((yr,w@value,w@a))
        for (i,k),rows in sorted(by_target.items()):
            table = np.array(sorted(rows))
            assert np.array_equal(table[:,0], np.arange(1993,2023))
            changes.append(table[24:29,1:].mean(0)-table[:24,1:].mean(0))
            buckets[k,valid[i,k,2017][0][4:6]].append(changes[-1])
        equal_month = np.mean([np.mean([np.mean(v, axis=0) for (k,m),v in buckets.items() if k == lead],axis=0) for lead in leads],axis=0)
        delta=np.mean(changes,0)
        print("A-T", group, len(changes), "obs, model, diff", delta, delta[1]-delta[0], "months", equal_month, equal_month[1]-equal_month[0])
    for k in ("W01","W02","W03","W04","W05","W06","W07","W08","M01","M02","M03"):
        stage = {fc[i,k][0][4:6] for i in cal}
        at = {valid[i,k,2017][0][4:6] for i in dates}
        print(k, "Stage 1a months",len(stage),"A-T months", sorted(at))


if __name__ == "__main__":
    time_check(*inspect_grid())
    precheck()
