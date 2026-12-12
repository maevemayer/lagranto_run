#!/usr/bin/env python3
"""Cut-off lows and troughs (colindex2, Kasuga et al. 2021; Kasuga and Honda 2025) with their tracks, for the summers of
the all-TXx LAGRANTO runs (CMIP7 CNRM-ESM2-1e esm-hist, members r6 and r9: one event per JJA).

    python colindex2_cmip7.py scan    --member r6i1p1f1            which zg levels and frequencies exist (reads headers only)
    python colindex2_cmip7.py prepare --member r6i1p1f1            once: neighbour table + check against plain colindex2
    python colindex2_cmip7.py run     --member r6i1p1f1            all event summers, both levels, then the tables
    python colindex2_cmip7.py collect --member r6i1p1f1            only the tables again (e.g. another --region)

Input: zg on pressure levels. --freq day (default): daily means, as the Z500 of the May 2026 paper. --freq 6hr: instantaneous
6-hourly fields if the model has them (better tracks), in a folder of its own. Levels: 500 hPa and the available level nearest
--upper (300) between 200 and 400 hPa. Interpolated bilinearly to 1 degree as in the paper, whole Northern Hemisphere, so that
no search circle (up to 2100 km) is cut at a domain edge near the Atlantic.

Detection: the paper's settings (r 200-2100 km, SR < 3, Do > 0, xx > 0, smallest and largest radius removed, 7 of 8
neighbours). Lowest So: 500 hPa 3 m/100 km as in the paper, where a feature then counts from So >= 6 (column "strong");
upper level 10, for detection and tracking, so a track there ends when its low weakens below 10.
Tracking: colindex2's Track with its defaults (150 km/h), except that no short track is removed (DU = duration in hours, for
colindex2's own 36 h limit use DU >= 36). Season 1 May - 30 September: the trajectories need D-20 .. D+5.

Speed: colindex2 looks up the nearest grid points of 5 million circle points by brute force at every step, although they never
change. prepare does that once and keeps the result; the numbers are the same, and prepare stops if they are not.

Output in OUT/<model>_<exp>_<member>/<freq>/ :
  detections_z<level>_NH.csv     every detection of the hemisphere, colindex2's columns plus those listed in README.md
  detections_z<level>_NAtl.csv   all steps of every track that is in --region at least once (in_region marks the steps)
  tracks_z<level>_NAtl.csv       one row per such track
"""
import argparse
import glob
import os
import re
import shutil
import sys

import numpy as np
import pandas as pd
import xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools", "omega"))
from cmip7_paths import _versions  # noqa: E402

USER = os.environ.get("USER", "")
ROOTS = os.environ.get("ZG_ROOTS", "/bdd/CMIP7:/mnt/cnrm/esgf/data_climathon/MIP-DRS7/CMIP7").split(":")
RUNS = os.environ.get("EVENT_ROOTS", f"/scratchx/{USER}/lagranto_run/CMIP7/allTXx_ensclim9yr:"
                                     f"/homedata/{USER}/lagranto_run/CMIP7/allTXx_ensclim9yr").split(":")
EVENT_CSV = os.environ.get("EVENT_CSV", os.path.expanduser("~/lagranto_txx"))      # the series the runs were submitted from
WORK = os.environ.get("WORK", f"/scratchx/{USER}/colindex2_cmip7")
OUT = os.environ.get("OUT", f"/homedata/{USER}/colindex2_cmip7")

RADII = np.arange(200, 2101, 100)                              # km
DETECT = dict(ty="L", r=RADII, SR_thres=3.0, Do_thres=0.0, xx_thres=0.0, rm_rmin=True, rm_rmax=True, local_ex_req_num=7,
              gpu=False, nc=True, subs=False)                  # the paper; So_thres per level
SO_MIN = {"500": 3.0, "upper": 10.0}                           # m / 100 km: detection and tracking
SO_STRONG = {"500": 6.0, "upper": 10.0}                        # counts as a cut-off low or deep trough
UPPER_RANGE = (200, 400)
STEP = {"day": "D", "6hr": "6h"}
TIME_MEANING = {"day": "tavg", "6hr": "tpt"}                   # daily means; instantaneous (6-h means are not used)
SEASON = ("05-01", "09-30")
BEFORE, AFTER = 20, 5                                          # days around D that the trajectories cover
BOX_CENTRE = (-0.25, 49.75)                                    # LAGRANTO arrival box 5.5 W - 5 E, 44.5 - 55 N
LAT, LON = np.arange(0.0, 91.0), np.arange(0.0, 360.0)


# ---------------------------------------------------------------- input
def level_names(values):
    """hPa from a plev coordinate in Pa or hPa."""
    v = np.atleast_1d(np.asarray(values, "float64"))
    return v / 100 if v.max() > 1100 else v


def vertical(ds):
    return next((d for d in ds["zg"].dims if d not in ("time", "lat", "lon")), None)


def sources(model, exp, member, freq):
    """{level hPa: (version folder, branding)} in the first root that has this member's zg at this frequency."""
    for root in ROOTS:
        found = {}
        for grid in sorted(glob.glob(f"{root}/*/*/{model}/{exp}/{member}/glb/{freq}/zg/{TIME_MEANING[freq]}-*-hxy-*/*")):
            brand = grid.split("/")[-2]
            versions = _versions(grid)
            if not versions:
                continue
            single = re.fullmatch(r"(\d+)hPa", brand.split("-")[1])
            if single:
                levels = [float(single.group(1))]
            else:
                with xr.open_dataset(sorted(glob.glob(f"{versions[0]}/*.nc"))[0]) as ds:
                    dim = vertical(ds)
                    levels = level_names(ds[dim].values) if dim else []
            for p in levels:
                if single or round(p) not in found:            # a single-level file goes before a set of levels
                    found[round(p)] = (versions[0], brand)
        if found:
            return found
    return {}


def choose(found, upper):
    """{"500": 500, "upper": the available level nearest to upper}."""
    near = [p for p in found if UPPER_RANGE[0] <= p <= UPPER_RANGE[1]]
    if 500 not in found or not near:
        raise SystemExit(f"zg needed at 500 hPa and at one level in {UPPER_RANGE} hPa; available: {sorted(found) or 'none'}")
    return {"500": 500, "upper": min(near, key=lambda p: (abs(p - upper), p))}


def covers(path, first, last):
    """Does the period in the file name (_<t0>-<t1>.nc) overlap the years of first .. last (Timestamps)?"""
    m = re.search(r"_(\d{4})\d*-(\d{4})\d*(?:\.nc)?$", os.path.basename(path))
    return m is None or (int(m.group(1)) <= last.year and first.year <= int(m.group(2)))


def height(folder, level, times, freq):
    """zg (m) at level at these times on the 1 degree Northern Hemisphere."""
    files = [f for f in sorted(glob.glob(f"{folder}/*.nc")) if covers(f, times[0], times[-1])]
    parts = []
    for f in files:
        with xr.open_dataset(f) as ds:
            if not np.issubdtype(ds["time"].dtype, np.datetime64):
                raise SystemExit(f"{f}: calendar not supported")
            z = ds["zg"]
            dim = vertical(ds)
            if dim:
                k = np.flatnonzero(np.isclose(level_names(ds[dim].values), level))
                if not k.size:
                    raise SystemExit(f"{f}: no {level} hPa")
                z = z.isel({dim: int(k[0])})
            stamps = pd.DatetimeIndex(z["time"].values)
            stamps = stamps.normalize() if freq == "day" else stamps.round("min")      # daily means are stamped 12 UTC
            keep = np.flatnonzero(stamps.isin(times))
            if keep.size:
                z = z.isel(time=slice(int(keep[0]), int(keep[-1]) + 1)).load()
                z = z.assign_coords(time=stamps[keep[0]:keep[-1] + 1])
                parts.append(z.isel(time=np.flatnonzero(pd.DatetimeIndex(z.time.values).isin(times))))
    z = xr.concat(parts, "time").sortby("time") if parts else None
    if z is None or not pd.DatetimeIndex(z.time.values).equals(times):
        raise SystemExit(f"{folder}: {0 if z is None else z.sizes['time']} of {len(times)} steps "
                         f"{times[0]} .. {times[-1]} (missing or repeated)")
    z = z.drop_vars([c for c in z.coords if c not in ("time", "lat", "lon")]).sortby("lat").sortby("lon")
    z = z.sel(lat=slice(-5, 90)).transpose("time", "lat", "lon").astype("float64")
    z = xr.concat([z.isel(lon=[-1]).assign_coords(lon=z.lon.values[[-1]] - 360), z,
                   z.isel(lon=[0]).assign_coords(lon=z.lon.values[[0]] + 360)], "lon")
    z = z.interp(lat=LAT, lon=LON, method="linear", kwargs={"fill_value": "extrapolate"})  # the last row is near 89 N
    if not np.isfinite(z.values).all():
        raise SystemExit(f"{folder}: missing values at {level} hPa")
    usual = 7000 * np.log(1013 / level) * 1.07                   # m, rough; stops geopotential or a wrong level
    if abs(float(z.mean()) / usual - 1) > 0.2:
        raise SystemExit(f"{folder}: mean height {float(z.mean()):.0f} m at {level} hPa, about {usual:.0f} expected")
    return z.astype("float32").assign_attrs(units="m").assign_coords(level=int(level))


def events(model, exp, member):
    """{year: day D of the event}: the hottest JJA day of the box series, as the runs were submitted. Run folders are named
    after D; those already there must agree, and they are used alone if the series is not found."""
    runs = {pd.Timestamp(os.path.basename(d)) for root in RUNS
            for d in glob.glob(f"{root}/{model}_{exp}_{member}/[12]???-??-??")}
    series = f"{EVENT_CSV}/{model}_{exp}_{member}_box_tasmax_land.csv"
    if os.path.exists(series):
        s = pd.read_csv(series, index_col=0, parse_dates=True)["tasmax_box_land_C"]
        s = s[s.index.month.isin([6, 7, 8])]
        days = {d.year: d.normalize() for d in s.groupby(s.index.year).idxmax()}
        other = sorted(f"{d:%Y-%m-%d}" for d in runs if days.get(d.year) != d)
        if other:
            raise SystemExit(f"{member}: run folders that are not the hottest JJA day of {series}: {other}")
    else:
        days = {d.year: d for d in runs}
        if len(days) != len(runs):
            raise SystemExit(f"{member}: more than one run folder in a year")
    print(f"{member}: {len(days)} events, {len(runs)} run folders so far", flush=True)
    return dict(sorted(days.items()))


# ---------------------------------------------------------------- colindex2 with the neighbours looked up once
class Neighbours:
    """Replaces the two nearest-point searches of colindex2.modules by a table: the formulas are colindex2's."""

    def __init__(self, folder, record=False):
        import colindex2.modules as mod
        self.mod, self.folder, self.record = mod, folder, record
        self.original = (mod._interp_stencils1d_torch, mod._local_ex1d_torch)
        self.table = {}

    def __enter__(self):
        if not self.record:
            t = self.mod.torch
            self.table = {n: t.from_numpy(np.load(f"{self.folder}/{n}.npy")) for n in ("idx", "dist", "knn")}
        self.mod._interp_stencils1d_torch, self.mod._local_ex1d_torch = self.interp, self.extremum
        return self

    def __exit__(self, *_):
        self.mod._interp_stencils1d_torch, self.mod._local_ex1d_torch = self.original

    def xyz(self, lons, lats):
        t = self.mod.torch
        la, lo = t.deg2rad(lats), t.deg2rad(lons)
        return t.stack([t.cos(la) * t.cos(lo), t.cos(la) * t.sin(lo), t.sin(la)], dim=1)

    def save(self, name, parts):
        value = np.concatenate(parts)
        np.save(f"{self.folder}/{name}.npy", value)
        self.table[name] = self.mod.torch.from_numpy(value)

    def interp(self, lons, lats, xs, ys, ar, chunk_size):
        t = self.mod.torch
        if self.record and "idx" not in self.table:
            target, mesh = self.xyz(t.ravel(xs), t.ravel(ys)), self.xyz(lons, lats)
            idx, dist = [], []
            for start in range(0, len(target), chunk_size):
                d, i = t.topk(t.cdist(target[start:start + chunk_size], mesh, p=2), 4, dim=1, largest=False)
                idx.append(i.numpy().copy())
                dist.append(d.numpy().copy())
            self.save("idx", idx)
            self.save("dist", dist)
        d, idx = self.table["dist"], self.table["idx"]
        if len(idx) != int(np.prod(tuple(xs.shape))):
            raise SystemExit(f"{self.folder}: neighbour table of another grid, run prepare again")
        total = t.sum(d, dim=1)                                  # inverse-distance-like weights of colindex2
        value = t.sum(ar[idx] * (total.unsqueeze(1) - d), dim=1) / (3 * total)
        value[total == 0] = 0.0
        return t.reshape(value, tuple(xs.shape))

    def extremum(self, ar, minmax, lons, lats, require, chunk_size, ar2=None):
        t = self.mod.torch
        if self.record and "knn" not in self.table:
            points = self.xyz(lons, lats)
            self.save("knn", [t.topk(t.mm(points[s:s + chunk_size], points.t()), k=9, dim=1, largest=True)[1][:, 1:].numpy().copy()
                              for s in range(0, len(points), chunk_size)])
        sign = -1 if minmax == "min" else 1
        v = ar * sign
        mask = (v.unsqueeze(1) > v[self.table["knn"]]).sum(dim=1) >= require
        return mask if ar2 is None else mask & (v >= ar2 * sign)


def detect(z, folder, so_min, chunk, neighbours=None):
    """colindex2's detection of all steps of z into folder/V."""
    from colindex2 import Detect
    os.makedirs(folder, exist_ok=True)
    before = os.getcwd()
    os.chdir(folder)
    try:
        if neighbours and not os.path.exists("_stencil_coords.npy"):
            os.symlink(f"{neighbours.folder}/_stencil_coords.npy", "_stencil_coords.npy")
        for k in range(z.sizes["time"]):
            Detect(z.isel(time=k), odir=".", So_thres=so_min, chunk_size=chunk, **DETECT)
            shutil.rmtree("AS", ignore_errors=True)              # the slope field of each step, not needed
    finally:
        os.chdir(before)


def chunk_size(memory_gb):
    return int(max(1000, memory_gb * 1e9 / (3 * 4 * LAT.size * LON.size)))


def prepare(args, found, levels, days):
    """The neighbour table, and proof that it changes nothing: one step with plain colindex2 and one with the table."""
    from colindex2 import Detect  # noqa: F401  (stops here if it is not installed)
    import colindex2.modules as mod
    for name, want in (("_interp_stencils1d_torch", 6), ("_local_ex1d_torch", 7)):
        if not hasattr(mod, name) or getattr(mod, name).__code__.co_argcount != want:
            raise SystemExit(f"colindex2.modules.{name} is not the one of version 2.11.0: the table cannot be used")
    table = f"{WORK}/neighbours_1deg"
    shutil.rmtree(table, ignore_errors=True)
    os.makedirs(table + "/plain")
    day = next(iter(days.values()))
    z = height(found[500][0], 500, pd.DatetimeIndex([day]), args.freq)
    chunk = chunk_size(args.memory_gb)
    print(f"plain colindex2 on {day:%Y-%m-%d}, 500 hPa ...", flush=True)
    detect(z, f"{table}/plain", SO_MIN["500"], chunk)
    shutil.copy(f"{table}/plain/_stencil_coords.npy", table)
    print("neighbour table ...", flush=True)
    with Neighbours(table, record=True) as n:
        detect(z, f"{table}/record", SO_MIN["500"], chunk, n)
    with Neighbours(table) as n:
        detect(z, f"{table}/check", SO_MIN["500"], chunk, n)
    name = f"V/{day:%Y%m}/V-L-{day:%Y%m%d%H%M}-0500.csv"
    a, b = (pd.read_csv(f"{table}/{x}/{name}").select_dtypes("number") for x in ("plain", "check"))
    if len(a) == 0 or a.shape != b.shape or not np.allclose(a, b, rtol=1e-4, atol=1e-4, equal_nan=True):
        raise SystemExit("the neighbour table changes the detections: do not use it")
    open(f"{table}/CHECKED", "w").write(f"{day:%Y-%m-%d}: {len(a)} detections identical\n")
    print(f"identical: {len(a)} detections with and without the table -> {table}", flush=True)


# ---------------------------------------------------------------- one summer
def one_summer(job):
    """Detection and tracking of one year at both levels. Returns the year."""
    member_dir, year, levels, found, freq, chunk, threads = job
    from colindex2 import Track
    import colindex2.modules as mod
    if threads:
        mod.torch.set_num_threads(threads)
    times = pd.date_range(f"{year}-{SEASON[0]}", pd.Timestamp(f"{year}-{SEASON[1]}") + pd.Timedelta(hours=23), freq=STEP[freq])
    for kind, level in levels.items():
        done = f"{member_dir}/z{level}/{year}.csv"
        if os.path.exists(done):
            continue
        folder = f"{member_dir}/z{level}/work_{year}"
        shutil.rmtree(folder, ignore_errors=True)
        z = height(found[level][0], level, times, freq)
        with Neighbours(f"{WORK}/neighbours_1deg") as n:
            detect(z, folder, SO_MIN[kind], chunk, n)
        # thresholds at their lowest: a first or last step has DIST -2, so TOTDIST can be negative
        Track(odir=folder, ty="L", level=level, times=times, tlimit=150.0, DU_thres=0, TOTDIST_thres=-1e9)
        rows = [pd.read_csv(f) for f in sorted(glob.glob(f"{folder}/Vtc/??????/V-L-*-{level:04}.csv"))]
        table = pd.concat([r for r in rows if len(r)], ignore_index=True)
        n_found = sum(sum(1 for _ in open(f)) - 1 for f in glob.glob(f"{folder}/V/??????/V-L-*-{level:04}.csv"))
        if len(rows) != len(times) or len(table) != n_found:
            raise SystemExit(f"{year} {level} hPa: {len(rows)} of {len(times)} steps, {len(table)} of {n_found} detections tracked")
        table.to_csv(done + ".part", index=False)
        os.replace(done + ".part", done)
        shutil.rmtree(folder)
        print(f"{year} {level} hPa: {len(table)} detections, {table.ID.nunique()} tracks", flush=True)
    return year


# ---------------------------------------------------------------- tables
def distance_km(lon0, lat0, lon, lat):
    a, b, dl = np.deg2rad(lat0), np.deg2rad(lat), np.deg2rad(lon - lon0)
    return 2 * 6371 * np.arcsin(np.sqrt(np.sin((b - a) / 2) ** 2 + np.cos(a) * np.cos(b) * np.sin(dl / 2) ** 2))


def add_columns(t, day, member, level, kind, freq, region):
    """Columns of our own, added to colindex2's for one summer."""
    west, east, south, north = region
    t = t.assign(time=pd.to_datetime(t.time), lon=(t.lon + 180) % 360 - 180)
    none = t.ex == 0
    t["lonX"] = ((t.lonX + 180) % 360 - 180).mask(none)          # position and height of the closed centre
    t[["latX", "valX"]] = t[["latX", "valX"]].mask(none)
    t[["DIST", "SPEED", "DIR"]] = t[["DIST", "SPEED", "DIR"]].where(t[["DIST", "SPEED", "DIR"]] >= 0)      # -2: no value
    strong = t.So >= SO_STRONG[kind]
    t["type"] = np.where(none, "trough", "cut-off low")
    t["strong"] = strong.astype(int)
    t["in_region"] = (t.lon.between(west, east) & t.lat.between(south, north)).astype(int)
    t["box_km"] = distance_km(*BOX_CENTRE, t.lon, t.lat).round(0)
    t["event_day"] = f"{day:%Y-%m-%d}"
    t["lag_days"] = (t.time - day) / pd.Timedelta(days=1)
    t["in_trajectory_period"] = ((t.lag_days >= -BEFORE) & (t.lag_days < AFTER + 1)).astype(int)
    t.insert(0, "track", [f"{member.split('i')[0]}_{day.year}_z{level}_{i}" for i in t.ID])
    t.insert(0, "member", member)
    return t.sort_values(["ID", "time"])


def track_table(t, freq):
    """One row per track."""
    hours = {"day": 24, "6hr": 6}[freq]
    rows = []
    for name, g in t.groupby("track", sort=False):
        peak, first, last = g.loc[g.So.idxmax()], g.iloc[0], g.iloc[-1]
        closed, low = g[g.ex == 1], g[(g.ex == 1) & (g.strong == 1)]
        near = g.loc[g.box_km.idxmin()]
        row = {"member": first.member, "track": name, "event_day": first.event_day, "start": first.time, "end": last.time,
               "steps": len(g), "duration_h": len(g) * hours, "lon_start": first.lon, "lat_start": first.lat, "lon_end": last.lon,
               "lat_end": last.lat, "So_max": peak.So, "time_So_max": peak.time, "lon_So_max": peak.lon, "lat_So_max": peak.lat,
               "ro_So_max": peak.ro, "Do_So_max": peak.Do, "So_mean": g.So.mean(), "ro_mean": g.ro.mean(),
               "closed_steps": len(closed), "strong_low_steps": len(low), "So_max_closed": closed.So.max(),
               "first_closed": closed.time.min(), "last_closed": closed.time.max(),
               "lon_first_closed": closed.lon.iloc[0] if len(closed) else np.nan,
               "lat_first_closed": closed.lat.iloc[0] if len(closed) else np.nan,
               "path_km": distance_km(g.lon.values[:-1], g.lat.values[:-1], g.lon.values[1:], g.lat.values[1:]).sum(),
               "quasi_stationary_h": g.QS.max(), "split_from": first.SPLIT if first.SPLIT > 0 else np.nan,
               "merged_into": last.MERGE if last.MERGE > 0 else np.nan, "region_steps": g.in_region.sum(),
               "trajectory_period_steps": g.in_trajectory_period.sum(), "box_km_min": near.box_km, "time_box_km_min": near.time}
        day0 = g[g.lag_days.between(0, 0.99)]
        row["on_event_day"] = int(len(day0) > 0)
        row["box_km_event_day"] = day0.box_km.min()
        rows.append(row)
    return pd.DataFrame(rows)


def collect(args, member_dir, out, levels, days):
    os.makedirs(out, exist_ok=True)
    for kind, level in levels.items():
        have = {y: f"{member_dir}/z{level}/{y}.csv" for y in days}
        missing = [y for y, f in have.items() if not os.path.exists(f)]
        if missing:
            print(f"{level} hPa: {len(missing)} summers not there yet: {missing}")
        tables = [add_columns(pd.read_csv(f), days[y], args.member, level, kind, args.freq, args.region)
                  for y, f in have.items() if y not in missing]
        if not tables:
            continue
        every = pd.concat(tables, ignore_index=True)
        atlantic = every[every.track.isin(every.track[every.in_region == 1].unique())]
        tracks = track_table(atlantic, args.freq)
        for name, t in ((f"detections_z{level}_NH", every), (f"detections_z{level}_NAtl", atlantic),
                        (f"tracks_z{level}_NAtl", tracks)):
            t.to_csv(f"{out}/{name}.csv", index=False, float_format="%.6g")
        region = atlantic[atlantic.in_region == 1]
        strong = region[region.strong == 1]
        print(f"{args.member} {level} hPa, {len(tables)} summers, in the region: {len(region)} detections, {len(tracks)} tracks; "
              f"So >= {SO_STRONG[kind]:g}: {int((strong.ex == 1).sum())} cut-off low steps, {int((strong.ex == 0).sum())} "
              f"trough steps -> {out}", flush=True)


# ---------------------------------------------------------------- command line
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["scan", "prepare", "run", "collect"])
    ap.add_argument("--model", default="CNRM-ESM2-1e")
    ap.add_argument("--exp", default="esm-hist")
    ap.add_argument("--member", required=True)
    ap.add_argument("--freq", choices=list(STEP), default="day")
    ap.add_argument("--upper", type=float, default=300, help="hPa, the wanted second level (default: %(default)s)")
    ap.add_argument("--years", type=int, nargs=2, metavar=("FIRST", "LAST"), help="only these event summers")
    ap.add_argument("--region", type=float, nargs=4, default=[-80, 20, 20, 75], metavar=("W", "E", "S", "N"),
                    help="North Atlantic of the tables (default: %(default)s)")
    ap.add_argument("--workers", type=int, default=12, help="summers at the same time, one thread each")
    ap.add_argument("--memory-gb", type=float, default=4.0, help="for the brute-force search of prepare")
    args = ap.parse_args(argv)
    if args.step == "scan":
        for freq in STEP:
            found = sources(args.model, args.exp, args.member, freq)
            print(f"{args.member} {freq} zg ({TIME_MEANING[freq]}): {sorted(found) or 'none'}")
            for path, brand in sorted(set(found.values())):
                files = sorted(glob.glob(f"{path}/*.nc"))
                print(f"   {brand}: {len(files)} files, {os.path.basename(files[0])} .. {os.path.basename(files[-1])}\n   {path}")
        days = events(args.model, args.exp, args.member)
        print("   " + " ".join(f"{d:%Y-%m-%d}" for d in days.values()))
        return
    found = sources(args.model, args.exp, args.member, args.freq)
    levels = choose(found, args.upper)
    days = events(args.model, args.exp, args.member)
    if args.years:
        days = {y: d for y, d in days.items() if args.years[0] <= y <= args.years[1]}
    if not days:
        raise SystemExit(f"no events of {args.member} in {EVENT_CSV} or {RUNS}")
    print(f"{args.member}, {args.freq} zg at {levels['500']} and {levels['upper']} hPa, {len(days)} summers "
          f"{min(days)}-{max(days)}", flush=True)
    if args.step == "prepare":
        return prepare(args, found, levels, days)
    name = f"{args.model}_{args.exp}_{args.member}/{args.freq}"
    member_dir, out = f"{WORK}/{name}", f"{OUT}/{name}"
    if args.step == "run":
        if not os.path.exists(f"{WORK}/neighbours_1deg/CHECKED"):
            raise SystemExit("run the prepare step first")
        for level in levels.values():
            os.makedirs(f"{member_dir}/z{level}", exist_ok=True)
        jobs = [(member_dir, y, levels, found, args.freq, chunk_size(args.memory_gb), 1 if args.workers > 1 else 0) for y in days]
        if args.workers > 1:
            from concurrent.futures import ProcessPoolExecutor
            import multiprocessing
            with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                list(pool.map(one_summer, jobs))
        else:
            for job in jobs:
                one_summer(job)
    collect(args, member_dir, out, levels, days)


if __name__ == "__main__":
    main()
