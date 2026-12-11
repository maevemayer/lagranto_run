#!/usr/bin/env python3
"""Heatwave events over the UK-France box for LAGRANTO runs, ranked two ways with ONE index for every model.

Index: box mean of daily-maximum 2 m temperature (CMIP6 day/tasmax, CMIP7 day/tas tmax-h2m-hxy-*) over the
LAGRANTO arrival box (-5.5..5.0E, 44.5..55.0N), land cells only (sftlf > 50 %), weights = fractional overlap
with the box x cos(lat). One event per summer (June-August), only years with 6-hourly model levels (6hrLev ua,
va, ta; CMIP7 6hr tpt-al) for the trajectories AND a full 9-year climatology window.

  hottest   : warmest summer day of each year (absolute index value)
  anomalous : largest anomaly of each summer against the climatology the trajectories use: the same 9 years
              (centred on the event year, shifted to stay inside the 6hrLev years) and a 21-day running mean
              of the calendar day (as TCLIM in prepare_cmip6.py)

Prints both top lists, the overlap, and the submit commands for case_studies/CMIP6 (arrivals D-5 .. D+6, with
CLIM_FIRST_YEAR / CLIM_LAST_YEAR set to the years used here). Writes the daily series with climatology and
anomaly to OUTDIR/<model>_<exp>_<member>_box_tasmax_land.csv.

Usage (from the repo root on spiritx):
  CMIP6_POOL=/bdd/CMIP6 python TXx/rank_box_events.py MRI-ESM2-0 --member r1i1p1f1
  CMIP6_POOL=/bdd/CMIP6 python TXx/rank_box_events.py EC-Earth3 --member r1i1p1f1
  python TXx/rank_box_events.py CNRM-ESM2-1e --era 7 --exp esm-hist --member r6i1p1f1
  CMIP7_ROOT=/mnt/cnrm/esgf/data_climathon/MIP-DRS7/CMIP7 python TXx/rank_box_events.py CNRM-ESM2-1e --era 7 \
      --exp esm-hist --member r9i1p1f1
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools", "omega"))

BOX = (-5.5, 5.0, 44.5, 55.0)       # lon0, lon1, lat0, lat1 (arrival box)
BEFORE, AFTER, BACK = 5, 6, 15      # arrivals D-5 .. D+6; 15-day back-trajectories
CLIM_NYEARS, CLIM_DAYS = 9, 21
SEASON = (6, 7, 8)

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--era", default="6", choices=["6", "7"])
ap.add_argument("--exp", default="historical")
ap.add_argument("--member", required=True)
ap.add_argument("--top", type=int, default=6)
ap.add_argument("--outdir", default=os.path.expanduser("~/lagranto_txx"))
a = ap.parse_args()
os.environ["CMIP6_MEMBER"] = a.member          # cmip7_paths: search only this member

os.environ.setdefault("CMIP6_POOL", "/bdd/CMIP6")
import omega_check as oc  # noqa: E402
if a.era == "7":
    import cmip7_paths  # noqa: E402
    cmip7_paths.install(oc)


def overlap(b0, b1, a0, a1):
    return np.clip(np.minimum(b1, a1) - np.maximum(b0, a0), 0, None)


def box_weights(ds):
    """Fractional overlap of each cell with BOX x cos(lat) (as find_record_heatwave.py)."""
    lat, lon = ds["lat"].values, ds["lon"].values
    lb = ds["lat_bnds"].values if "lat_bnds" in ds else np.stack([lat - np.gradient(lat) / 2, lat + np.gradient(lat) / 2], 1)
    ob = ds["lon_bnds"].values if "lon_bnds" in ds else np.stack([lon - np.gradient(lon) / 2, lon + np.gradient(lon) / 2], 1)
    lb, ob = np.sort(lb, 1), np.sort(ob, 1)
    fy = overlap(lb[:, 0], lb[:, 1], BOX[2], BOX[3]) / (lb[:, 1] - lb[:, 0])
    l0, l1 = BOX[0] % 360, BOX[1] % 360
    parts = [(l0, 360.0), (0.0, l1)] if l0 > l1 else [(l0, l1)]
    ovl = sum(overlap(ob[:, 0], ob[:, 1], p0, p1) for p0, p1 in parts)
    ovl += sum(overlap(ob[:, 0] - 360, ob[:, 1] - 360, p0, p1) for p0, p1 in parts)
    fx = ovl / (ob[:, 1] - ob[:, 0])
    w = fy[:, None] * fx[None, :] * np.cos(np.deg2rad(lat))[:, None]
    return xr.DataArray(w, dims=("lat", "lon"), coords={"lat": lat, "lon": lon})


def newest(pattern):
    """Newest version directory with files among the directories matching pattern (CMIP7 layout)."""
    for g in sorted(glob.glob(pattern)):
        vs = cmip7_paths._versions(g)
        if vs:
            return vs[0]
    return None


def stamps(path):
    """First and last time stamp in the file names of a directory."""
    fs = sorted(glob.glob(f"{path}/*.nc"))
    t = [os.path.basename(f)[:-3].rsplit("_", 1)[-1].split("-") for f in fs]
    return pd.Timestamp(t[0][0][:8]), pd.Timestamp(t[-1][1][:8]), fs


# ---------------- input folders
tag = f"{a.model} {a.exp} {a.member}"
if a.era == "6":
    tx = oc.version_dirs(a.model, "day", "tasmax", a.exp).get(a.member)
    lf = oc.version_dirs(a.model, "fx", "sftlf", a.exp)
    lf = lf.get(a.member) or (lf[sorted(lf)[0]] if lf else None)
else:
    R = f"{cmip7_paths.ROOT}/*/*/{a.model}/{a.exp}"
    tx = newest(f"{R}/{a.member}/glb/day/tas/tmax-h2m-hxy-*/*")
    lf = newest(f"{R}/{a.member}/glb/fx/sftlf/ti-u-hxy-*/*") or newest(f"{R}/*/glb/fx/sftlf/ti-u-hxy-*/*")
lev = oc.version_dirs(a.model, "6hrLev", "ta", a.exp).get(a.member)
for name, p in (("daily tasmax", tx), ("sftlf", lf), ("6-hourly model-level ta", lev)):
    if not p:
        sys.exit(f"{tag}: no {name} found under {oc.POOL}")
l0, l1, _ = stamps(lev)
Y0 = l0.year if (l0.month, l0.day) == (1, 1) else l0.year + 1                  # first full 6hrLev year
Y1 = (l1 - pd.Timedelta(hours=1)).year                                          # last 6hrLev year
print(f"{tag}\n  tasmax {tx}\n  sftlf  {lf}\n  6hrLev ta {lev}: {l0.date()} .. {l1.date()} -> years {Y0}-{Y1}")

# ---------------- daily box series (land only)
d0, d1, fs = stamps(tx)
fs = [f for f in fs if int(os.path.basename(f)[:-3].rsplit("_", 1)[-1][:4]) <= Y1
      and int(os.path.basename(f)[:-3].rsplit("-", 1)[-1][:4]) >= Y0]
ds = xr.open_mfdataset(fs, combine="by_coords", data_vars="minimal", coords="minimal", compat="override")
var = "tasmax" if "tasmax" in ds else "tas"
w = box_weights(ds)
land = xr.open_dataset(sorted(glob.glob(f"{lf}/*.nc"))[0])["sftlf"].squeeze(drop=True)
if land.shape != w.shape or np.abs(land["lat"].values - w["lat"].values).max() > 1e-3 \
        or np.abs(((land["lon"].values - w["lon"].values + 180) % 360) - 180).max() > 1e-3:
    sys.exit(f"{tag}: sftlf grid {land.shape} differs from the tasmax grid {w.shape}")
w = (w * (land.values > 50)).where(lambda x: x > 0, drop=True)
x = ds[var].sel(lat=w["lat"], lon=w["lon"])
t = pd.DatetimeIndex(x["time"].values)
keep = np.where(t.month.isin([5, 6, 7, 8, 9]) & (t.year >= Y0) & (t.year <= Y1))[0]
s = ((x.isel(time=keep) * w).sum(("lat", "lon")) / w.sum()).load() - 273.15
s = pd.Series(s.values, index=pd.DatetimeIndex(s["time"].values).normalize(), name="tasmax_box_land_C")
print(f"  box {BOX}: {int(w.notnull().sum())} land cells with weight; {s.index[0].date()} .. {s.index[-1].date()}")

# ---------------- climatology as TCLIM: 9 years kept inside Y0..Y1, 21-day running mean of the calendar day
tab = s.groupby([s.index.year, s.index.dayofyear]).mean().unstack()
tab = tab.T.rolling(CLIM_DAYS, center=True, min_periods=CLIM_DAYS).mean().T
clim = pd.Series(np.nan, index=s.index, name="clim_C")
cw = {}
for y in range(Y0, Y1 + 1):
    c0 = min(max(y - CLIM_NYEARS // 2, Y0), Y1 - CLIM_NYEARS + 1)
    cw[y] = f"{c0}-{c0 + CLIM_NYEARS - 1}"
    m = s.index.year == y
    clim[m] = tab.loc[c0:c0 + CLIM_NYEARS - 1].mean().reindex(s.index[m].dayofyear).values
out = pd.DataFrame({"tasmax_box_land_C": s, "clim_C": clim, "anomaly_K": s - clim})
os.makedirs(a.outdir, exist_ok=True)
csv = os.path.join(a.outdir, f"{a.model}_{a.exp}_{a.member}_box_tasmax_land.csv")
out.to_csv(csv, float_format="%.3f")

# ---------------- one event per summer, inside the trajectory period
jja = out[out.index.month.isin(SEASON)]
ok = (jja.index - pd.Timedelta(days=BEFORE + BACK + 1) >= l0) & (jja.index + pd.Timedelta(days=AFTER + 1) <= l1)
jja = jja[ok]
g = jja.groupby(jja.index.year)
hot = jja.loc[g["tasmax_box_land_C"].idxmax()].sort_values("tasmax_box_land_C", ascending=False)
ano = jja.loc[g["anomaly_K"].idxmax()].sort_values("anomaly_K", ascending=False)


def show(df, title):
    print(f"\n{title}")
    print("   day          Tmax C   clim C   anomaly K   clim years")
    for d, r in df.head(a.top).iterrows():
        print(f"  {d.date()}   {r.tasmax_box_land_C:6.2f}   {r.clim_C:6.2f}   {r.anomaly_K:+6.2f}      {cw[d.year]}")


show(hot, "HOTTEST: warmest summer day of each year, ranked by box-mean Tmax")
show(ano, "MOST ANOMALOUS: largest anomaly of each summer vs the 9-year 21-day climatology, ranked by anomaly")
both = sorted(set(hot.index[:3]) & set(ano.index[:3]))
print(f"\nin both top-3 lists: {', '.join(str(d.date()) for d in both) or 'none'}")
print(f"daily series -> {csv}")

env = (f"CMIP_ERA={a.era} " + (f"CMIP7_ROOT={cmip7_paths.ROOT} " if a.era == "7" else "")
       + f"CMIP6_MODEL={a.model} CMIP6_EXP={a.exp} CMIP6_MEMBER={a.member} CLIM_FIRST_YEAR={Y0} CLIM_LAST_YEAR={Y1}")
for title, df in (("hottest", hot), ("most anomalous", ano)):
    days = df.index[:3]
    print(f"\nsubmit the top 3 {title}:\n  cd ~/code/lagranto_run/case_studies/CMIP6 && export {env} && " + " && ".join(
        f"TRAJ_START={(d - pd.Timedelta(days=BEFORE)).date()} TRAJ_END={(d + pd.Timedelta(days=AFTER)).date()} ./submit_cmip6.sh"
        for d in days))
