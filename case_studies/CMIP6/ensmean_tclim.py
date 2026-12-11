#!/usr/bin/env python3
"""Ensemble-mean TCLIM for prepare_cmip6.py (TCLIM_DIR).

The paper rule for TCLIM (21-day running mean of T per 6-h slot, averaged over a centred 9-year window around
the event year), applied to the ENSEMBLE MEAN of T instead of the event member's own T. Internal variability
of one member's decade then stays in the anomaly, and one climatology serves every member.

  pass 1  python ensmean_tclim.py --year Y      (one Slurm array task per year, ensmean_tclim.slurm)
          mean over TCLIM_MEMBERS of the 6-hourly ta, 21-day running mean per 6-h slot, reduced-grid
          reconstruction (as prepare_cmip6.undo_regrid), latitude rows >= LAT_MIN - 3 deg, warm season
          TCLIM_SEASON of year Y  ->  TCLIM_DIR/ensrm_<Y>.nc   (native grid, levels top -> surface)
  pass 2  prepare_cmip6.py with TCLIM_DIR set: TCLIM(t) = mean of ensrm_<y> at the calendar time of t over
          clim_years(event year), i.e. the same 9-year window and CLIM_FIRST_YEAR..CLIM_LAST_YEAR as before.

Member mean, year mean, running mean and reconstruction are all linear, so this equals the mean over the
members of the per-member TCLIMs of the old rule (to float precision).

  python ensmean_tclim.py --list [--roots /bdd/CMIP7,/mnt/...]   members with 6-hourly ta and their years

Environment (config.sh): CMIP_ERA, CMIP6_MODEL, CMIP6_EXP, CMIP7_ROOT / CMIP6_POOL, LAT_MIN, OMEGA_RESULTS;
  TCLIM_MEMBERS  comma-separated, "member" or "member@root" (root: another data pool with the same layout)
  TCLIM_DIR      output folder
  TCLIM_SEASON   MM-DD,MM-DD stored per year (default 05-08,09-08: JJA events, D-5..D+5, 15-day trajectories)
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
import xarray as xr

# prepare_cmip6 reads the run settings at import; only the model settings matter here
for k, v in {"DATA_DIR": os.environ.get("TCLIM_DIR", "."), "TRAJ_START": "2000-01-01",
             "TRAJ_END": "2000-01-01"}.items():
    os.environ.setdefault(k, v)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prepare_cmip6 as pc  # noqa: E402

oc = pc.oc
ENV = os.environ
SEASON = ENV.get("TCLIM_SEASON", "05-08,09-08").split(",")
LAT_KEEP = pc.LAT_MIN - 3.0              # native rows bracketing LAT_MIN for the interpolation in to_regular


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def default_root():
    if pc.CMIP_ERA == "7":
        import cmip7_paths
        return cmip7_paths.ROOT
    return oc.POOL


DEFAULT_ROOT = default_root()


def set_root(root):
    """Data pool of the next file search (module globals read at call time)."""
    oc.POOL = root
    if pc.CMIP_ERA == "7":
        import cmip7_paths
        cmip7_paths.ROOT = root


def members():
    out = []
    for x in ENV.get("TCLIM_MEMBERS", "").split(","):
        if x.strip():
            m, _, root = x.strip().partition("@")
            out.append((m, root or DEFAULT_ROOT))
    if not out:
        raise SystemExit("set TCLIM_MEMBERS (comma-separated, member or member@root)")
    return out


def ta_dir(member, root, w0, w1):
    set_root(root)
    os.environ["CMIP6_MEMBER"] = member
    dirs = pc.covering("ta", w0, w1)
    if member not in dirs:
        raise SystemExit(f"{pc.MODEL} {pc.EXP} {member}: no 6-hourly ta covering "
                         f"{w0:%Y-%m-%d}..{w1:%Y-%m-%d} under {root}")
    return dirs[member]


# ------------------------------------------------------------------ --list
def list_members(roots):
    os.environ["CMIP6_MEMBER"] = ""
    for root in roots:
        set_root(root)
        dirs = oc.version_dirs(pc.MODEL, "6hrLev", "ta", pc.EXP)
        print(f"{root}: {len(dirs)} members with 6-hourly ta")
        for m in sorted(dirs, key=lambda s: int(s[1:].split("i")[0]) if s[1:].split("i")[0].isdigit() else 0):
            n = len(glob.glob(os.path.join(dirs[m], "*.nc")))
            print(f"  {m:12s} {oc._period(dirs[m])}  ({n} files)  {dirs[m]}")


# ------------------------------------------------------------------ pass 1
def one_year(y, outdir):
    out = os.path.join(outdir, f"ensrm_{y}.nc")
    if os.path.exists(out):
        log(f"{out} exists - skipped")
        return
    s0, s1 = (pd.Timestamp(f"{y}-{d}") for d in SEASON)
    w0 = s0 - pd.Timedelta(days=pc.HALF_WIN)
    w1 = s1 + pd.Timedelta(days=pc.HALF_WIN, hours=18)
    days = pd.date_range(w0, w1.normalize(), freq="D")
    mem = members()
    log(f"{pc.MODEL} {pc.EXP} {y}: ensemble mean of {len(mem)} members, read {w0:%Y-%m-%d}..{w1:%Y-%m-%d}, "
        f"store {s0:%m-%d}..{s1:%m-%d}, rows >= {LAT_KEEP} N -> {out}")
    dirs = {m: ta_dir(m, r, w0, w1) for m, r in mem}
    for m, _ in mem:
        log(f"  {m}: {dirs[m]}")

    ref = None
    slots = []
    for hh in (0, 6, 12, 18):
        acc = None
        for m, _ in mem:
            ds = pc.open_var(dirs[m], w0, w1)
            A, B, vdim, flip = oc.half_level_coeffs(ds, "ta")
            if ref is None:
                ref = (A, B, ds.sizes["lon"])
                pc.load_regrid_table(m, ds.sizes["lon"])
            elif not (len(A) == len(ref[0]) and np.allclose(A, ref[0]) and np.allclose(B, ref[1])):
                raise SystemExit(f"{m}: vertical coefficients differ from {mem[0][0]}")
            ta = pc.on_levels(ds["ta"], vdim, flip)
            x = ta.isel(time=(ta["time"].dt.hour == hh).values).load().astype("float32")
            d = pd.DatetimeIndex(x["time"].values).normalize()
            if len(d) != len(days) or not (d == days).all():
                raise SystemExit(f"{m} ta {y} {hh:02d} UTC: {len(d)} days in {w0:%Y-%m-%d}..{w1:%Y-%m-%d}, "
                                 f"expected {len(days)} (missing or repeated time steps)")
            if acc is None:
                acc = x
            else:
                if not (np.allclose(x["lat"], acc["lat"]) and np.allclose(x["lon"], acc["lon"])):
                    raise SystemExit(f"{m}: grid differs from {mem[0][0]}")
                acc = acc + x.values
            del ds, ta, x
        ens = acc / len(mem)
        r = ens.rolling(time=2 * pc.HALF_WIN + 1, center=True, min_periods=2 * pc.HALF_WIN + 1).mean()
        r = r.sel(time=slice(s0, s1 + pd.Timedelta(hours=18)))
        if bool(np.isnan(r.values).any()):
            raise SystemExit(f"{y} {hh:02d} UTC: running mean undefined inside the stored season")
        r = pc.undo_regrid(r.astype("float32"))           # sorted by latitude, ascending
        r = r.sel(lat=r["lat"] >= LAT_KEEP).astype("float32")
        slots.append(r)
        log(f"  {hh:02d} UTC done ({r.sizes['time']} days)")
        del acc, ens

    ta = xr.concat(slots, dim="time").sortby("time")
    ta = ta.assign_coords(lev=np.arange(ta.sizes["lev"]))
    ta.attrs = {"units": "K", "long_name": "ensemble-mean 21-day running-mean air temperature per 6-h slot"}
    dsout = xr.Dataset({"ta": ta, "ap_half": ("nhalf", ref[0]), "b_half": ("nhalf", ref[1])})
    dsout["lev"].attrs = {"long_name": "model level index, top -> surface"}
    dsout.attrs = {"model": pc.MODEL, "experiment": pc.EXP, "year": y,
                   "members": ",".join(m for m, _ in mem), "n_members": len(mem),
                   "season": ",".join(SEASON), "running_mean_days": 2 * pc.HALF_WIN + 1,
                   "reduced_grid_reconstruction": int(bool(getattr(oc, "UNREGRID", None))),
                   "created_by": "case_studies/CMIP6/ensmean_tclim.py"}
    os.makedirs(outdir, exist_ok=True)
    tmp = out + f".tmp{os.getpid()}"
    nl, ny, nx = ta.sizes["lev"], ta.sizes["lat"], ta.sizes["lon"]
    dsout.to_netcdf(tmp, encoding={"ta": {"dtype": "float32", "chunksizes": (1, nl, ny, nx)}})
    os.replace(tmp, out)
    log(f"wrote {out} ({os.path.getsize(out) / 1e9:.2f} GB)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--roots", default="", help="--list: comma-separated pools (default: the configured one)")
    ap.add_argument("--year", type=int)
    ap.add_argument("--first-year", type=int, help="with SLURM_ARRAY_TASK_ID: year = first + task id")
    a = ap.parse_args()
    if a.list:
        return list_members([r for r in a.roots.split(",") if r] or [DEFAULT_ROOT])
    y = a.year
    if y is None and a.first_year is not None and "SLURM_ARRAY_TASK_ID" in ENV:
        y = a.first_year + int(ENV["SLURM_ARRAY_TASK_ID"])
    if y is None:
        ap.error("--list, --year Y, or --first-year Y0 inside a Slurm array")
    outdir = ENV.get("TCLIM_DIR")
    if not outdir:
        raise SystemExit("set TCLIM_DIR")
    one_year(y, outdir)


if __name__ == "__main__":
    main()
