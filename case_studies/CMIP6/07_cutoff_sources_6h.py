#!/usr/bin/env python3
"""Stage 07 - how much of the arrival temperature anomaly is made near a cut-off low (rwb), and by which process.

Source-sink attribution after Papritz and Roethlisberger (2023, GRL, "A novel temperature anomaly source diagnostic"):
along each back-trajectory the change of TA = T - TCLIM in every 6-h interval is the sum of the stage-05 terms
(advection, adiabatic, diabatic, seasonal; K/s at step s = interval s-1 -> s). Each interval's contribution is placed
at the interval's midpoint (lon, lat, p, time). TA at arrival = TA at the start of the integration ("initial") + the sum
of all contributions (+ a small residual of the discretisation, printed). Positive contributions are sources, negative
ones sinks.

Each midpoint is then placed relative to the nearest cut-off low of an rwb run (centre from lows_steps.csv, linear in
time between the 6-hourly rwb steps), in units of the low's size r = median r_max_km over its isentropes at that step
(intensity_isentropes.csv), or of a fixed radius (--fixed-km):

  distance   0-1, 1-2, 2-3 r, and "none" (3 r or more from every low, or no low at that time)
  quadrant   NE, SE, SW, NW of the centre (bearing from the centre to the point): east flank = NE + SE
  layer      p >= 700 hPa, 400-700, < 400 hPa (at the midpoint)

The nearest low is the one with the smallest distance / r. Results are means over the arrival trajectories (K per
trajectory), so they add up to the mean TA at arrival.

Overlap with the low's area, as De Vries et al. attribute to PV features (needs lows_labels.nc in --lows: the 3D mask of
each accepted low, isentrope x lat x lon, every rwb step). An interval belongs to a low when one of its two ends, each at
its own time, lies
  3d       inside the low's mask on the isentrope of the parcel (THETA, nearest isentrope within half a step);
  column   inside the low's footprint (its mask on any isentrope), i.e. above or below it;
  <B km    within B km of the footprint (--buffer-km, default 250 500), or
  <B r     within B times that low's r_max at that time (--buffer-r, e.g. 0.5 1 2; r = median r_max over its
           isentropes, intensity_isentropes.csv), so that the flank scales with the low's size; or
  <r_half  (--flank r_half) within r_half of that low's centre at that time: the radius outside r_max where its own
           mean tangential wind has fallen to half of v_max (rwb intensity, median over its isentropes). The low's own
           circulation, measured per low and step. Distance classes and the low-centred map are then in units of r_half;
otherwise "outside". The classes are exclusive (3d counts once, in "3d"); "column" and the buffers are read cumulatively
in the summary. Output: <out>_overlap.csv (process x kind x class x layer), <out>_overlap_by_low.csv, and in _map.nc the
sources and sinks of the overlapping intervals (*_overlap: 3d + column) and of the flank zone (*_flank: outside the column,
within the largest buffer, at the same time) on the 1 degree grid.

  --integrate full      (default, as Papritz and Roethlisberger) the whole trajectory; "initial" = TA at its first valid
                        point (360 h back unless it leaves the data)
  --integrate genesis   only after the TA genesis of the paper (Hotz et al. 2024: the last point back with the arrival
                        sign of TA), as stage 05's integrated_terms; "initial" = TA at the genesis
  --shift-hours H       control: the lows H hours later than they were (e.g. 120 and -120). The share near a low that
                        the shifted lows also get is what the geometry gives by chance; attribution is not causation.
  --hot-only            only trajectories with TA > 0 at arrival
  --arrival-p MIN MAX   only trajectories arriving between these pressures (hPa), e.g. 850 1000 for the lower
                        troposphere (start points are 1000-200 hPa every 50 hPa)
  --arrivals FROM TO    only arrivals in this period (e.g. D-2 .. D+1, YYYY-MM-DDTHH)

Inputs:  --terms DIR   lagrangian_terms_YYYYMMDD_HH.nc of stage 05 (default $NC_RESULTS_DIR/traj_netcdfs)
         --lows DIR    an rwb events folder (.../events[_set]/devries_model: lows.csv, lows_steps.csv,
                       intensity_isentropes.csv), from the same data as the trajectories (model run: rwb on the
                       P-files; ERA5: rwb on ERA5, copied from Levante)
Output:  <out>_table.csv       process x kind (source, sink, net) x distance x quadrant x layer: mean K per trajectory
         <out>_by_arrival.csv  per arrival time: mean TA, per process net total and net within 2 r (east flank too)
         <out>_overlap.csv     process x kind x overlap class (3d, column, <B km, outside) x layer: mean K per trajectory
         <out>_by_low.csv      per low: net contribution per process within 2 r of it (and its east flank), K per trajectory
         <out>_map.nc          sources and sinks per process on a 1 degree grid (mean K per trajectory in each cell), and
                               *_rel: the same relative to the nearest low, east_r / north_r in units of its r (0.25 r
                               cells, within 3 r): the composite in the low's frame
         and on screen the share of trajectory time within 0-1, 1-2, 2-3 r of a low (compare with --shift-hours)
         (default out: $NC_RESULTS_DIR/cutoff_sources[_genesis][_shift<H>h])

Usage (spiritx, thesis env, after stage 05; source config.sh first or give --terms/--out):
    python 07_cutoff_sources_6h.py --lows /scratchx/$USER/rwb_cmip6/<model>/<day>/events/devries_model
The same script serves case_studies/June_2026 (ERA5): only the stage-05 output and the rwb folder differ.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

PROCS = ["advection", "adiabatic", "diabatic", "seasonal"]
DIST_EDGES = [1.0, 2.0, 3.0]
DIST_NAMES = ["0-1r", "1-2r", "2-3r", "none"]
QUADS = ["NE", "SE", "SW", "NW", "-"]
LAYERS = ["p>=700", "400-700", "p<400"]
KINDS = ["source", "sink"]
RE_KM = 6371.0
REL_MAX, REL_STEP = 3.0, 0.25                      # low-relative map: -3 .. 3 r east and north of the centre


# --------------------------------------------------------------------------- lows
def load_lows(folder, all_lows=False, fixed_km=None, shift_hours=0.0, radius="r_max"):
    """One row per low and 6-hourly time: lon (-180..180), lat, r_km (median r_max or r_half over its isentropes)."""
    lows = pd.read_csv(f"{folder}/lows.csv")
    st = pd.read_csv(f"{folder}/lows_steps.csv", parse_dates=["time"])
    if "phase" in st:
        st = st[st.phase == "cutoff"]
    if not all_lows:
        st = st[st.low.isin(lows.low[lows.accepted.astype(bool)])]
    st = st.drop_duplicates(["low", "time"])[["low", "time", "lon", "lat"]].copy()
    if fixed_km:
        st["r_km"] = float(fixed_km)
    else:
        path = f"{folder}/intensity_isentropes.csv"
        if not os.path.exists(path):
            sys.exit(f"{path} missing: run rwb intensity, or give --fixed-km")
        iso = pd.read_csv(path, parse_dates=["time"])
        col = "r_half_km" if radius == "r_half" else "r_max_km"
        if col not in iso:
            sys.exit(f"{path} has no {col}: rerun rwb intensity (r_half since 2026-12-11)")
        r = iso.groupby(["low", "time"])[col].median().rename("r_km").reset_index()
        st = st.merge(r, on=["low", "time"], how="left")
        st["r_km"] = st.r_km.fillna(st.r_km.median() if st.r_km.notna().any() else 500.0)
    st["lon"] = (st.lon + 180.0) % 360.0 - 180.0
    st["time"] = st.time + pd.Timedelta(hours=shift_hours)
    return st.sort_values(["time", "low"]).reset_index(drop=True)


class LowsInTime:
    """Centres and sizes of the lows at any time, linear between the rwb steps of each low."""

    def __init__(self, st):
        self.by_time = {np.datetime64(t, "ns"): g for t, g in st.groupby("time")}
        self.times = np.array(sorted(self.by_time), dtype="datetime64[ns]")
        self.dt = np.median(np.diff(self.times)) if self.times.size > 1 else np.timedelta64(6, "h")

    def at(self, t):
        t = np.datetime64(t, "ns")
        i = np.searchsorted(self.times, t)
        if i < self.times.size and self.times[i] == t:
            g = self.by_time[self.times[i]]
            return g.lon.values, g.lat.values, g.r_km.values, g.low.values
        t0 = self.times[i - 1] if i > 0 else None
        t1 = self.times[i] if i < self.times.size else None
        if t0 is not None and t1 is not None and t1 - t0 > self.dt:
            t0 = t1 = None                                       # a gap in the rwb period
        a = self.by_time[t0].set_index("low") if t0 is not None else None
        b = self.by_time[t1].set_index("low") if t1 is not None else None
        if a is None and b is None:
            return np.array([]), np.array([]), np.array([]), np.array([], int)
        if a is None or b is None:                               # edge of the period: the nearest step, if close
            g, tg = (a, t0) if a is not None else (b, t1)
            if abs(t - tg) > self.dt / 2:
                return np.array([]), np.array([]), np.array([]), np.array([], int)
            return g.lon.values, g.lat.values, g.r_km.values, g.index.values
        w = float((t - t0) / (t1 - t0))
        both = a.index.intersection(b.index)
        dlon = ((b.loc[both, "lon"] - a.loc[both, "lon"] + 180.0) % 360.0) - 180.0
        lon = ((a.loc[both, "lon"] + w * dlon + 180.0) % 360.0) - 180.0
        lat = a.loc[both, "lat"] + w * (b.loc[both, "lat"] - a.loc[both, "lat"])
        r = a.loc[both, "r_km"] + w * (b.loc[both, "r_km"] - a.loc[both, "r_km"])
        only = [(g, g.index.difference(both)) for g, near in ((a, w <= 0.5), (b, w >= 0.5)) if near]
        lon = np.r_[lon.values, *[g.loc[ix, "lon"].values for g, ix in only]]
        lat = np.r_[lat.values, *[g.loc[ix, "lat"].values for g, ix in only]]
        r = np.r_[r.values, *[g.loc[ix, "r_km"].values for g, ix in only]]
        ids = np.r_[np.asarray(both), *[np.asarray(ix) for g, ix in only]].astype(int)
        return lon, lat, r, ids                                      # a low born or ended in between: kept for half the step


def place(lon, lat, lows):
    """Distance class, quadrant class and number of the nearest low (by distance / r; -1: none) of points (n,)."""
    llon, llat, r, ids = lows
    n = lon.size
    if llon.size == 0:
        return np.full(n, 3), np.full(n, 4), np.full(n, -1), np.full(n, np.nan), np.full(n, np.nan)
    p1, p2 = np.deg2rad(llat)[None], np.deg2rad(lat)[:, None]
    dl = np.deg2rad(lon[:, None] - llon[None])
    cosd = np.clip(np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(dl), -1, 1)
    scaled = RE_KM * np.arccos(cosd) / r[None]
    j = np.argmin(scaled, axis=1)
    d = scaled[np.arange(n), j]
    p1j, dlj = p1[0, j], dl[np.arange(n), j]
    bearing = np.degrees(np.arctan2(np.sin(dlj) * np.cos(p2[:, 0]),
                                    np.cos(p1j) * np.sin(p2[:, 0]) - np.sin(p1j) * np.cos(p2[:, 0]) * np.cos(dlj))) % 360
    dist = np.searchsorted(DIST_EDGES, d, side="right")                  # 0, 1, 2, 3 (= none)
    quad = np.where(dist < 3, np.minimum((bearing // 90).astype(int), 3), 4)
    b = np.deg2rad(bearing)
    return dist, quad, np.where(dist < 3, np.asarray(ids)[j], -1), d * np.sin(b), d * np.cos(b)   # east, north in r


class LowMasks:
    """lows_labels.nc of rwb (accepted lows, cut-off part): which low a point lies in, on its isentrope or in the column,
    or how far from a low's footprint. Kept as sorted flat indices of the non-zero cells, one entry per rwb step."""

    def __init__(self, path, buffers_km, shift_hours=0.0, r_of=None):
        from scipy.spatial import cKDTree
        self.KD = cKDTree
        self.ds = xr.open_dataset(path)
        self.lat, self.lon = self.ds.lat.values.astype(float), self.ds.lon.values.astype(float)
        self.theta = self.ds.theta_level.values.astype(float)
        self.dlat, self.dlon = self.lat[1] - self.lat[0], self.lon[1] - self.lon[0]
        self.dth = self.theta[1] - self.theta[0] if self.theta.size > 1 else 5.0
        self.times = self.ds.time.values.astype("datetime64[ns]") + np.timedelta64(int(shift_hours * 3600), "s")
        self.buffers = sorted(buffers_km)
        self.r_of = r_of            # {(time, low): r_max km}: buffers are then multiples of that low's r_max at that time
        self.r_default = float(np.median(list(r_of.values()))) if r_of else None
        self.cache = {}

    def _step(self, i):
        if i not in self.cache:
            low = self.ds["low"].isel(time=i).values
            low = np.where(np.isfinite(low), low, 0).astype(np.int32)
            nz = np.flatnonzero(low)
            col = np.where(low > 0, low, 0)
            foot = np.zeros(low.shape[1:], np.int32)
            for k in range(low.shape[0] - 1, -1, -1):                    # lowest isentrope wins in the column
                foot = np.where(col[k] > 0, col[k], foot)
            fz = np.flatnonzero(foot)
            tree = None
            if fz.size:
                iy, ix = np.unravel_index(fz, foot.shape)
                tree = self.KD(self._xyz(self.lat[iy], self.lon[ix]))
            self.cache[i] = (nz, low.ravel()[nz], fz, foot.ravel()[fz], tree)
        return self.cache[i]

    @staticmethod
    def _xyz(lat, lon):
        la, lo = np.deg2rad(lat), np.deg2rad(lon)
        return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]

    def classify(self, lon, lat, theta, t):
        """(class, low) for points at time t: 0 3d, 1 column, 2.. buffers, last outside (low -1)."""
        n, out = lon.size, len(self.buffers) + 2
        cls, low = np.full(n, out), np.full(n, -1)
        i = np.searchsorted(self.times, np.datetime64(t, "ns"))
        cand = [j for j in (i - 1, i) if 0 <= j < self.times.size]
        if not cand:
            return cls, low
        j = min(cand, key=lambda j: abs(self.times[j] - np.datetime64(t, "ns")))
        if abs(self.times[j] - np.datetime64(t, "ns")) > np.timedelta64(3, "h"):
            return cls, low
        nz, ids, fz, fids, tree = self._step(j)
        if fz.size == 0:
            return cls, low
        lon_g = lon % 360.0 if self.lon.min() >= 0 else ((lon + 180.0) % 360.0) - 180.0
        iy = np.rint((lat - self.lat[0]) / self.dlat).astype(int)
        ix = np.rint((lon_g - self.lon[0]) / self.dlon).astype(int) % self.lon.size
        ok = (iy >= 0) & (iy < self.lat.size)
        iy = np.clip(iy, 0, self.lat.size - 1)
        flat2 = iy * self.lon.size + ix
        k = np.clip(np.searchsorted(fz, flat2), 0, fz.size - 1)
        in_col = ok & (fz[k] == flat2)
        il = np.rint((theta - self.theta[0]) / self.dth).astype(int) if theta is not None else np.full(n, -1)
        lev_ok = ok & np.isfinite(theta if theta is not None else np.nan) & (il >= 0) & (il < self.theta.size)
        flat3 = (np.clip(il, 0, self.theta.size - 1) * self.lat.size + iy) * self.lon.size + ix
        k3 = np.clip(np.searchsorted(nz, flat3), 0, max(nz.size - 1, 0))
        in3 = lev_ok & (nz.size > 0) & (nz[k3] == flat3)
        cls[in_col], low[in_col] = 1, fids[k[in_col]]
        cls[in3], low[in3] = 0, ids[k3[in3]]
        rest = ~in_col & ok
        if rest.any() and self.buffers:
            if self.r_of:
                r_all = [v for (tt, _), v in self.r_of.items() if tt == self.times[j]] or [self.r_default]
                reach = max(self.buffers) * max(r_all)
            else:
                reach = max(self.buffers)
            d, q = tree.query(self._xyz(lat[rest], lon[rest]), distance_upper_bound=2 * np.sin(reach / 2 / RE_KM) + 1e-9)
            km = 2 * RE_KM * np.arcsin(np.minimum(d, 2.0) / 2)
            near = fids[np.minimum(q, fids.size - 1)]                       # the low of the nearest footprint cell
            if self.r_of:
                scale = np.array([self.r_of.get((self.times[j], int(x)), self.r_default) for x in near])
            else:
                scale = np.ones(near.size)
            c = np.full(rest.sum(), out)
            lid = np.full(rest.sum(), -1)
            for b, bval in enumerate(self.buffers):
                hit = (c == out) & np.isfinite(d) & (km <= bval * scale)
                c[hit], lid[hit] = 2 + b, near[hit]
            cls[rest], low[rest] = c, lid
        return cls, low


# --------------------------------------------------------------------------- trajectories
def genesis_step(ta):
    """(traj,) index into the ascending step axis: the TA genesis of stage 05 (Hotz et al. 2024)."""
    ta0 = ta[:, -1]
    opp = (ta * ta0[:, None] < 0)
    opp[:, -1] = False
    idx = np.arange(ta.shape[1])[None]
    first_opp = np.where(opp, idx, -1).max(axis=1)                       # latest opposite sign back from arrival
    earliest = np.where(np.isfinite(ta), idx, ta.shape[1]).min(axis=1)
    return np.where(first_opp >= 0, first_opp + 1, earliest)


def arrival_time(path):
    stamp = os.path.basename(path).replace("lagrangian_terms_", "").replace(".nc", "")
    return pd.Timestamp(f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]} {stamp[9:11]}:00")


def step_hours(ds):
    if "time" in ds:
        d = np.abs(np.diff(ds["time"].values, axis=-1))
        d = d[np.isfinite(d) & (d > 0)]
        if d.size:
            return float(np.median(d))
    return 6.0


def one_file(path, lows, args, acc, grid, time_share, per_low, masks=None, acc_ov=None, per_low_ov=None):
    t_arr = arrival_time(path)
    with xr.open_dataset(path) as ds:
        ds = ds.sortby("step").load()
    lon = ((ds["lon"].values + 180.0) % 360.0) - 180.0
    lat, p, ta = ds["lat"].values, ds["p"].values, ds["TA"].values
    hours = step_hours(ds)
    keep = np.isfinite(ta[:, -1])
    if args.hot_only:
        keep &= ta[:, -1] > 0
    if args.arrival_p:
        keep &= (ds["p"].values[:, -1] >= min(args.arrival_p)) & (ds["p"].values[:, -1] <= max(args.arrival_p))
    if not keep.any():
        return None
    th = ds["THETA"].values[keep] if "THETA" in ds else None
    lon, lat, p, ta = lon[keep], lat[keep], p[keep], ta[keep]
    terms = {k: ds[k].values[keep] * hours * 3600.0 for k in PROCS}      # K per interval, at the interval's end step
    n, m = ta.shape
    steps = ds["step"].values
    valid = np.isfinite(lon) & np.isfinite(lat) & np.isfinite(p) & np.isfinite(ta)
    earliest = np.where(valid, np.arange(m)[None], m).min(axis=1)
    start = genesis_step(np.where(valid, ta, np.nan)) if args.integrate == "genesis" else earliest
    start = np.minimum(start, m - 1)
    initial = ta[np.arange(n), start]
    total = np.zeros(n)
    row = {"arrival": t_arr, "n": n, "TA": ta[:, -1].mean(), "initial": initial.mean()}
    near = {k: np.zeros(n) for k in PROCS}
    east = {k: np.zeros(n) for k in PROCS}
    full = {k: np.zeros(n) for k in PROCS}
    nov = len(args.buffers) + 3
    ov = {k: np.zeros((n, nov)) for k in PROCS}
    for i in range(1, m):                                                # interval i-1 -> i, value stored at i
        use = (i > start) & valid[:, i] & valid[:, i - 1]
        if not use.any():
            continue
        dlon = ((lon[:, i] - lon[:, i - 1] + 180.0) % 360.0) - 180.0
        lon_m = ((lon[:, i - 1] + dlon / 2 + 180.0) % 360.0) - 180.0
        lat_m, p_m = 0.5 * (lat[:, i] + lat[:, i - 1]), 0.5 * (p[:, i] + p[:, i - 1])
        t_mid = t_arr + pd.Timedelta(hours=(steps[i] - 0.5) * hours)
        dist, quad, low, xr_, yr_ = place(lon_m[use], lat_m[use], lows.at(t_mid))
        inside = (np.abs(xr_) < REL_MAX) & (np.abs(yr_) < REL_MAX)
        jx = np.floor((xr_[inside] + REL_MAX) / REL_STEP).astype(int)
        jy = np.floor((yr_[inside] + REL_MAX) / REL_STEP).astype(int)
        np.add.at(time_share, dist, 1.0)
        for k, name in enumerate(PROCS):
            v = np.nan_to_num(terms[name][use, i])
            for lid in np.unique(low[dist < 2]):
                sel = (low == lid) & (dist < 2)
                d = per_low.setdefault(int(lid), np.zeros((len(PROCS), 3)))
                d[k, 0] += v[sel].sum()
                d[k, 1] += v[sel & (quad <= 1)].sum()
                if k == 0:
                    d[0, 2] += sel.sum()
        layer = np.where(p_m[use] >= 700, 0, np.where(p_m[use] >= 400, 1, 2))
        if masks is not None:
            ends = []
            for e in (i - 1, i):
                t_e = t_arr + pd.Timedelta(hours=steps[e] * hours)
                c, lid = masks.classify(lon[use, e], lat[use, e], None if th is None else th[use, e], t_e)
                if args.flank == "r_half":               # flank = within r_half of that low's centre, outside its column
                    c = np.where(c == 2, 3, c)
                    dd, _, near_low, _, _ = place(lon[use, e], lat[use, e], lows.at(t_e))
                    f_ = (c == 3) & (dd == 0)
                    c, lid = np.where(f_, 2, c), np.where(f_, near_low, lid)
                ends.append((c, lid))
            first = ends[0][0] <= ends[1][0]
            ocls = np.where(first, ends[0][0], ends[1][0])
            olow = np.where(first, ends[0][1], ends[1][1])
        iy = np.clip(np.floor(lat_m[use] - grid["lat0"]).astype(int), 0, grid["ny"] - 1)
        ix = np.floor(lon_m[use] + 180.0).astype(int) % 360
        for k, name in enumerate(PROCS):
            v = np.nan_to_num(terms[name][use, i])
            total[use] += v
            full[name][use] += v
            near[name][use] += np.where(dist < 2, v, 0.0)
            east[name][use] += np.where((dist < 2) & (quad <= 1), v, 0.0)
            for s, part in enumerate((np.maximum(v, 0), np.minimum(v, 0))):
                np.add.at(acc, (k, s, dist, quad, layer), part)
                np.add.at(grid["map"], (k, s, iy, ix), part)
                np.add.at(grid["rel"], (k, s, jy, jx), part[inside])
                if masks is not None:
                    np.add.at(acc_ov, (k, s, ocls, layer), part)
                    hit = ocls <= 1
                    np.add.at(grid["ov"], (k, s, iy[hit], ix[hit]), part[hit])
                    fl = (ocls >= 2) & (ocls < 2 + len(args.buffers))
                    np.add.at(grid["fl"], (k, s, iy[fl], ix[fl]), part[fl])
            if masks is not None:
                np.add.at(ov[name], (np.flatnonzero(use), ocls), v)
                for lid in np.unique(olow[olow >= 0]):
                    d = per_low_ov.setdefault(int(lid), np.zeros((len(PROCS), nov)))
                    np.add.at(d[k], ocls[olow == lid], v[olow == lid])
    row["residual"] = (ta[:, -1] - initial - total).mean()
    row["residual_rms"] = np.sqrt(np.mean((ta[:, -1] - initial - total) ** 2))
    for name in PROCS:
        row[f"{name}_total"] = full[name].mean()
        row[f"{name}_within2r"] = near[name].mean()
        row[f"{name}_within2r_east"] = east[name].mean()
        if masks is not None:
            c = ov[name].mean(axis=0)
            row[f"{name}_in3d"] = c[0]
            row[f"{name}_incolumn"] = c[0] + c[1]
            for b, bname in enumerate(args.buffer_names):
                row[f"{name}_within{bname}"] = c[:2 + b + 1].sum()
    return row, initial.sum(), n


def main(argv=None):
    nc = os.environ.get("NC_RESULTS_DIR", "")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--terms", default=os.path.join(nc, "traj_netcdfs") if nc else None)
    ap.add_argument("--lows", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--integrate", choices=["full", "genesis"], default="full")
    ap.add_argument("--fixed-km", type=float, default=None)
    ap.add_argument("--shift-hours", type=float, default=0.0)
    ap.add_argument("--all-lows", action="store_true", help="also cut-offs that are not accepted lows")
    ap.add_argument("--hot-only", action="store_true")
    ap.add_argument("--arrivals", nargs=2, default=None, metavar=("FROM", "TO"))
    ap.add_argument("--arrival-p", nargs=2, type=float, default=None, metavar=("MIN", "MAX"))
    ap.add_argument("--buffer-km", nargs="*", type=float, default=[250.0, 500.0])
    ap.add_argument("--flank", choices=["buffers", "r_half"], default="buffers",
                    help="r_half: flank = within r_half of the low's centre (its own circulation), outside its column")
    ap.add_argument("--buffer-r", nargs="*", type=float, default=None,
                    help="flank zones in units of the nearest low's r_max at that time (e.g. 0.5 1 2), instead of km")
    ap.add_argument("--no-overlap", action="store_true", help="skip the mask overlap even if lows_labels.nc is there")
    ap.add_argument("--only-lows", type=int, nargs="*", default=None,
                    help="distance classes and low-centred map (*_rel) for these lows only, e.g. 650")
    args = ap.parse_args(argv)
    if not args.terms:
        sys.exit("--terms not given and NC_RESULTS_DIR not set (source config.sh)")
    files = sorted(glob.glob(os.path.join(args.terms, "lagrangian_terms_*.nc")))
    if args.arrivals:
        a, b = (pd.Timestamp(x) for x in args.arrivals)
        files = [f for f in files if a <= arrival_time(f) <= b]
    if not files:
        sys.exit(f"no lagrangian_terms_*.nc in {args.terms} (for the arrivals asked)")
    out = args.out or os.path.join(nc or ".", "cutoff_sources" + ("_genesis" if args.integrate == "genesis" else "")
                                   + (f"_shift{args.shift_hours:+g}h" if args.shift_hours else "")
                                   + ("_fixed%gkm" % args.fixed_km if args.fixed_km else ""))
    st = load_lows(args.lows, args.all_lows, args.fixed_km, args.shift_hours,
                   radius="r_half" if args.flank == "r_half" else "r_max")
    if args.only_lows:                       # distance classes and the low-centred map for these lows only
        st = st[st.low.isin(args.only_lows)].reset_index(drop=True)
    lows = LowsInTime(st)
    print(f"[07] {len(files)} arrival files, {st.low.nunique()} lows ({st.time.min()} .. {st.time.max()}), "
          f"integrate {args.integrate}, shift {args.shift_hours:g} h", flush=True)
    acc = np.zeros((len(PROCS), 2, len(DIST_NAMES), len(QUADS), len(LAYERS)))
    grid = {"lat0": 0.0, "ny": 90}
    grid["map"] = np.zeros((len(PROCS), 2, grid["ny"], 360))
    nrel = int(round(2 * REL_MAX / REL_STEP))
    grid["rel"] = np.zeros((len(PROCS), 2, nrel, nrel))
    grid["ov"] = np.zeros((len(PROCS), 2, grid["ny"], 360))
    grid["fl"] = np.zeros((len(PROCS), 2, grid["ny"], 360))
    rows, n_all, init_sum = [], 0, 0.0
    if args.flank == "r_half":
        args.buffers, unit, r_of = [1.0], "", None
    elif args.buffer_r:
        args.buffers, unit = sorted(args.buffer_r), "r"
        r_of = {(np.datetime64(t, "ns"), int(l)): r for t, l, r in zip(st.time, st.low, st.r_km)}
    else:
        args.buffers, unit, r_of = sorted(args.buffer_km), "km", None
    args.buffer_names = ["r_half"] if args.flank == "r_half" else [f"{b:g}{unit}" for b in args.buffers]
    label_file = os.path.join(args.lows, "lows_labels.nc")
    masks = None
    if not args.no_overlap and os.path.exists(label_file):
        masks = LowMasks(label_file, [] if args.flank == "r_half" else args.buffers, args.shift_hours, r_of)
        print(f"[07] overlap with the masks of {label_file} (flank zones {', '.join(args.buffer_names)}"
              + (" of each low's r_max at that time" if unit == "r" else "") + ")", flush=True)
    elif not args.no_overlap:
        print(f"[07] no {label_file}: overlap skipped", flush=True)
    ov_names = ["3d", "column"] + [f"<{b}" for b in args.buffer_names] + ["outside"]
    acc_ov = np.zeros((len(PROCS), 2, len(ov_names), len(LAYERS)))
    per_low_ov = {}
    time_share, per_low = np.zeros(4), {}
    for f in files:
        r = one_file(f, lows, args, acc, grid, time_share, per_low, masks, acc_ov, per_low_ov)
        if r is None:
            continue
        row, init, n = r
        rows.append(row)
        n_all += n
        init_sum += init
    if not n_all:
        sys.exit("no trajectories left (--hot-only, --arrivals, --arrival-p?)")
    acc /= n_all
    by_arr = pd.DataFrame(rows)
    by_arr.to_csv(f"{out}_by_arrival.csv", index=False, float_format="%.4f")

    idx = pd.MultiIndex.from_product([PROCS, KINDS, DIST_NAMES, QUADS, LAYERS],
                                     names=["process", "kind", "distance", "quadrant", "layer"])
    table = pd.Series(acc.ravel(), index=idx, name="K").reset_index()
    table = table[~((table.distance == "none") ^ (table.quadrant == "-"))]   # "none" only with "-", and vice versa
    net = table.groupby(["process", "distance", "quadrant", "layer"], as_index=False).K.sum().assign(kind="net")
    table = pd.concat([table, net])[["process", "kind", "distance", "quadrant", "layer", "K"]]
    table.to_csv(f"{out}_table.csv", index=False, float_format="%.5f")

    lat = grid["lat0"] + 0.5 + np.arange(grid["ny"])
    lon = -179.5 + np.arange(360)
    rel = -REL_MAX + REL_STEP / 2 + REL_STEP * np.arange(nrel)
    xr.Dataset({**{f"{p}_{k}": (("lat", "lon"), grid["map"][i, s] / n_all)
                   for i, p in enumerate(PROCS) for s, k in enumerate(KINDS)},
                **{f"{p}_{k}_rel": (("north_r", "east_r"), grid["rel"][i, s] / n_all)
                   for i, p in enumerate(PROCS) for s, k in enumerate(KINDS)},
                **({f"{p}_{k}_overlap": (("lat", "lon"), grid["ov"][i, s] / n_all)
                    for i, p in enumerate(PROCS) for s, k in enumerate(KINDS)} if masks is not None else {}),
                **({f"{p}_{k}_flank": (("lat", "lon"), grid["fl"][i, s] / n_all)
                    for i, p in enumerate(PROCS) for s, k in enumerate(KINDS)} if masks is not None else {})},
               coords={"lat": lat, "lon": lon, "north_r": rel, "east_r": rel},
               attrs={"units": "K per arrival trajectory", "integrate": args.integrate, "lows": os.path.abspath(args.lows),
                      "shift_hours": args.shift_hours, "trajectories": n_all}).to_netcdf(f"{out}_map.nc")

    w = by_arr.n / by_arr.n.sum()
    ta_mean = float((by_arr.TA * w).sum())
    print(f"[07] {n_all} trajectories; mean TA at arrival {ta_mean:+.2f} K = initial {init_sum / n_all:+.2f} K "
          f"+ processes {float(((by_arr.TA - by_arr.initial - by_arr.residual) * w).sum()):+.2f} K "
          f"+ residual {float((by_arr.residual * w).sum()):+.3f} K")
    print("  mean K per trajectory    total   within 2r  east flank 2r   sources 2r   sinks 2r")
    for i, p in enumerate(PROCS):
        tot = float((by_arr[f"{p}_total"] * w).sum())
        near = float((by_arr[f"{p}_within2r"] * w).sum())
        east = float((by_arr[f"{p}_within2r_east"] * w).sum())
        src, snk = acc[i, 0, :2].sum(), acc[i, 1, :2].sum()
        print(f"  {p:22s} {tot:+7.2f}   {near:+7.2f}     {east:+7.2f}      {src:+7.2f}    {snk:+7.2f}")
    share = 100 * time_share / time_share.sum()
    print("  share of trajectory time (6-h intervals) by distance: "
          + ", ".join(f"{d} {x:.0f} %" for d, x in zip(DIST_NAMES, share)))
    rows = [{"low": lid, "intervals_within2r": v[0, 2], **{f"{p}_within2r": v[k, 0] / n_all for k, p in enumerate(PROCS)},
             **{f"{p}_within2r_east": v[k, 1] / n_all for k, p in enumerate(PROCS)}} for lid, v in per_low.items()]
    by_low = pd.DataFrame(rows)
    if len(by_low):
        by_low["net_within2r"] = by_low[[f"{p}_within2r" for p in PROCS]].sum(axis=1)
        by_low = by_low.sort_values("net_within2r", key=abs, ascending=False)
        print("  lows with the largest net contribution within 2 r (K per trajectory):")
        cols = ["low", "intervals_within2r", "net_within2r"] + [f"{p}_within2r" for p in PROCS[:3]]
        print(by_low[cols].head(6).round(2).to_string(index=False))
    by_low.to_csv(f"{out}_by_low.csv", index=False, float_format="%.4f")
    if masks is not None:
        acc_ov /= n_all
        ix_ov = pd.MultiIndex.from_product([PROCS, KINDS, ov_names, LAYERS], names=["process", "kind", "overlap", "layer"])
        t_ov = pd.Series(acc_ov.ravel(), index=ix_ov, name="K").reset_index()
        net_ov = t_ov.groupby(["process", "overlap", "layer"], as_index=False).K.sum().assign(kind="net")
        pd.concat([t_ov, net_ov])[["process", "kind", "overlap", "layer", "K"]].to_csv(f"{out}_overlap.csv", index=False,
                                                                                     float_format="%.5f")
        print("  overlap with the low's mask, net K per trajectory (cumulative: 3d, column = 3d + column, "
              + ", ".join(f"<{b}" for b in args.buffer_names) + "; sources / sinks in the column):")
        for i, p in enumerate(PROCS):
            c = acc_ov[i].sum(axis=(0, 2))
            cum = np.cumsum(c[:-1])
            src, snk = acc_ov[i, 0, :2].sum(), acc_ov[i, 1, :2].sum()
            print(f"  {p:12s} " + "  ".join(f"{x:+6.2f}" for x in cum) + f"   outside {c[-1]:+6.2f}"
                  + f"   ({src:+.2f} / {snk:+.2f})")
        rows_l = []
        for lid, v in per_low_ov.items():
            r = {"low": lid}
            for k, p in enumerate(PROCS):
                cum = np.cumsum(v[k][:-1]) / n_all
                for name, x in zip(ov_names[:-1], cum):
                    r[f"{p}_{name}"] = x
            rows_l.append(r)
        bl = pd.DataFrame(rows_l)
        if len(bl):
            bl["net_column"] = bl[[f"{p}_column" for p in PROCS]].sum(axis=1)
            bl = bl.sort_values("net_column", key=abs, ascending=False)
            print("  lows with the largest net contribution in their column (3d + column), K per trajectory:")
            print(bl[["low", "net_column"] + [f"{p}_column" for p in PROCS[:3]] + [f"{p}_3d" for p in PROCS[:3]]]
                  .head(6).round(2).to_string(index=False))
        bl.to_csv(f"{out}_overlap_by_low.csv", index=False, float_format="%.4f")
    print(f"  -> {out}_table.csv, _by_arrival.csv, _by_low.csv, _map.nc" + (", _overlap.csv, _overlap_by_low.csv" if masks is not None else ""))


if __name__ == "__main__":
    main()
