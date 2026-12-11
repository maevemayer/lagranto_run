#!/usr/bin/env python3
"""python test_07_cutoff_sources.py   (numpy, pandas, xarray; a few MB, stops itself at 2 GB)

Synthetic check of stage 07: 200 trajectories along 47 N from 40 W (360 h back) to 0 E (arrival), sinking from 500 to
900 hPa; one cut-off low at 50 N 20 W with r_max 500 km (median of 400 and 600 km on two isentropes) for the whole period.
TA gets +1e-5 K/s of diabatic heating while the midpoint lies between 20 and 16 W (south-east of the low, within 1 r)
and +2e-6 K/s of advection everywhere else; TA at the start is -1 K. Expected, counted independently:
  * the diabatic source lies entirely in 0-1 r, SE, at 700-740 hPa; advection in 0-1 r only where it lies within 500 km of the centre; closure exact;
  * the same lows shifted by 3000 h: everything in "none";
  * --integrate genesis: TA crosses zero on the way, "initial" is TA at the genesis (> 0) and the terms add up again;
  * lows moving in time: the centre between two rwb steps is linear in time;
  * overlap with the mask (lows_labels.nc, 46-48 N 22-14 W on 320-325 K): with THETA 300 K the diabatic source is all
    "column" (below the low), none "3d"; the 250 km buffer as counted directly; --buffer-r 0.5 1 equals 250 / 500 km
    for this low of r = 500 km; --flank r_half: within r_half (1100 km) of the centre, outside the column, as counted
    directly; with THETA 320 K it is "3d".
"""
import importlib.util
import os
import resource
import shutil
import sys
import tempfile
import threading
import time

import numpy as np
import pandas as pd
import xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("stage07", os.path.join(HERE, "07_cutoff_sources_6h.py"))
s07 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s07)

ARRIVAL = pd.Timestamp("2026-05-27 00:00")
THETA = 300.0                                       # parcels below the low's isentropes (320, 325 K): "column", not "3d"
DT = 6 * 3600.0


def watchdog(limit_gb=2.0):
    unit = 1e9 if sys.platform == "darwin" else 1e6
    while True:
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / unit > limit_gb:
            print(f"stopped: more than {limit_gb} GB", flush=True)
            os._exit(1)
        time.sleep(0.1)


def write_terms(folder, n=200):
    steps = np.arange(-60, 1)
    lon = -40.0 + (steps + 60) * (40.0 / 60.0)
    lat = np.full(steps.size, 47.0) + np.linspace(-0.2, 0.2, n)[:, None] * 0      # all on 47 N
    p = 500.0 + (steps + 60) * (400.0 / 60.0)
    lon_mid = np.r_[np.nan, 0.5 * (lon[1:] + lon[:-1])]
    diab = np.where((lon_mid > -20) & (lon_mid < -16), 1e-5, 0.0)
    adv = np.where(np.isfinite(lon_mid) & (diab == 0), 2e-6, 0.0)
    ta = -1.0 + np.nancumsum((diab + adv) * DT)
    shape = (n, steps.size)
    b = lambda x: np.broadcast_to(x, shape).astype("float64")
    ds = xr.Dataset({"time": (("traj_id", "step"), b(steps * 6.0)), "lon": (("traj_id", "step"), b(lon)),
                     "lat": (("traj_id", "step"), b(lat)), "p": (("traj_id", "step"), b(p)),
                     "TA": (("traj_id", "step"), b(ta)), "THETA": (("traj_id", "step"), b(np.full(steps.size, THETA))), "advection": (("traj_id", "step"), b(np.where(np.isnan(lon_mid), np.nan, adv))),
                     "adiabatic": (("traj_id", "step"), b(np.where(np.isnan(lon_mid), np.nan, 0.0))),
                     "diabatic": (("traj_id", "step"), b(np.where(np.isnan(lon_mid), np.nan, diab))),
                     "seasonal": (("traj_id", "step"), b(np.where(np.isnan(lon_mid), np.nan, 0.0)))},
                    coords={"traj_id": np.arange(1, n + 1), "step": steps})
    ds.to_netcdf(f"{folder}/lagrangian_terms_{ARRIVAL:%Y%m%d_%H}.nc")
    return {"diab": diab * DT, "adv": adv * DT, "ta": ta, "lon_mid": lon_mid, "lon": lon}


def write_lows(folder, moving=False):
    times = pd.date_range(ARRIVAL - pd.Timedelta("17D"), ARRIVAL + pd.Timedelta("1D"), freq="6h")
    lon = 340.0 + (np.arange(times.size) * 1.0 if moving else 0.0)              # 20 W, given in 0..360 as rwb
    pd.DataFrame({"low": [7, 8], "accepted": [True, False]}).to_csv(f"{folder}/lows.csv", index=False)
    steps = pd.DataFrame({"low": 7, "time": times, "phase": "cutoff", "lon": lon, "lat": 50.0})
    far = pd.DataFrame({"low": 8, "time": times, "phase": "cutoff", "lon": 340.0, "lat": 47.0})   # not accepted
    pd.concat([steps, far]).to_csv(f"{folder}/lows_steps.csv", index=False)
    iso = pd.concat([pd.DataFrame({"low": 7, "time": times, "theta": th, "r_max_km": r, "r_half_km": rh})
                     for th, r, rh in ((320, 400.0, 1000.0), (325, 600.0, 1200.0))])
    iso.to_csv(f"{folder}/intensity_isentropes.csv", index=False)
    return times, lon


def write_labels(folder, times):
    """lows_labels.nc as rwb writes it: low 7 on 320 and 325 K over 46-48 N, 22-14 W (cells 0.5 deg, lon 0..360)."""
    lat, lon = np.arange(0.25, 90, 0.5), np.arange(0, 360, 0.5)
    th = np.arange(285.0, 361.0, 5.0)
    low = np.zeros((times.size, th.size, lat.size, lon.size), np.int32)
    iy = (lat >= 46) & (lat <= 48)
    ix = (lon >= 338) & (lon <= 346)
    for k in (list(th).index(320.0), list(th).index(325.0)):
        low[:, k][:, iy[:, None] & ix[None, :]] = 7
    xr.Dataset({"low": (("time", "theta_level", "lat", "lon"), low),
                "head": (("time", "theta_level", "lat", "lon"), np.zeros_like(low))},
               coords={"time": times, "theta_level": th, "lat": lat, "lon": lon}).to_netcdf(f"{folder}/lows_labels.nc")
    return lat[iy], lon[ix] - 360


def run(terms, lows, out, *extra):
    s07.main(["--terms", terms, "--lows", lows, "--out", out, *extra])
    return (pd.read_csv(f"{out}_table.csv"), pd.read_csv(f"{out}_by_arrival.csv"))


def test_all():
    tmp = tempfile.mkdtemp()
    try:
        terms, lows = f"{tmp}/terms", f"{tmp}/lows"
        os.makedirs(terms), os.makedirs(lows)
        truth = write_terms(terms)
        write_lows(lows)

        table, arr = run(terms, lows, f"{tmp}/a")
        net = table[table.kind == "net"]
        get = lambda proc, **sel: net[(net.process == proc) & np.logical_and.reduce(
            [net[k] == v for k, v in sel.items()] or [True])].K.sum()
        diab_total = np.nansum(truth["diab"])
        assert diab_total > 0
        assert np.isclose(get("diabatic", distance="0-1r", quadrant="SE", layer="p>=700"), diab_total), \
            (get("diabatic", distance="0-1r", quadrant="SE"), diab_total)
        assert np.isclose(get("diabatic"), diab_total)
        lm = truth["lon_mid"]
        d = s07.RE_KM * np.arccos(np.clip(np.sin(np.deg2rad(50)) * np.sin(np.deg2rad(47)) + np.cos(np.deg2rad(50))
                                          * np.cos(np.deg2rad(47)) * np.cos(np.deg2rad(lm + 20)), -1, 1))
        assert np.isclose(get("advection", distance="0-1r", quadrant="SE"),       # east of 16 W, still within 500 km
                          np.nansum(np.where((d < 500) & (lm > -20), truth["adv"], 0)))
        assert np.isclose(get("advection", distance="0-1r", quadrant="SW"), np.nansum(np.where((d < 500) & (lm < -20), truth["adv"], 0)))
        assert np.isclose(get("advection"), np.nansum(truth["adv"]))
        assert abs(arr.residual.iloc[0]) < 1e-9 and np.isclose(arr.initial.iloc[0], -1.0)
        assert np.isclose(arr.TA.iloc[0], truth["ta"][-1])
        assert np.isclose(arr.diabatic_within2r_east.iloc[0], diab_total)
        # advection within 2 r: midpoints at 47 N whose distance to (50 N, 20 W) is below 1000 km, counted directly
        assert np.isclose(arr.advection_within2r.iloc[0], np.nansum(np.where(d < 1000, truth["adv"], 0)))
        by_low = pd.read_csv(f"{tmp}/a_by_low.csv")
        assert list(by_low.low) == [7] and np.isclose(by_low.diabatic_within2r.iloc[0], diab_total)   # 8: not accepted
        assert np.isclose(by_low.advection_within2r.iloc[0], arr.advection_within2r.iloc[0])
        with xr.open_dataset(f"{tmp}/a_map.nc") as m:
            assert np.isclose(float(m.diabatic_source.sum()), diab_total)
            assert float(m.diabatic_source.sel(lat=47.5, lon=-17.5)) > 0 and float(m.diabatic_source.sel(lon=-30.5).sum()) == 0
            rel = m.diabatic_source_rel
            assert np.isclose(float(rel.sum()), diab_total)                       # all within 3 r, south-east of the centre
            assert float(rel.where((rel.east_r > 0) & (rel.north_r < 0)).sum()) == float(rel.sum())

        table, _ = run(terms, lows, f"{tmp}/b", "--shift-hours", "3000")
        net = table[table.kind == "net"]
        assert np.isclose(net[net.distance == "none"].K.sum(), net.K.sum()) and net.K.sum() > 0

        table, arr = run(terms, lows, f"{tmp}/c", "--integrate", "genesis")
        ta = truth["ta"]
        g = np.where(ta < 0)[0].max() + 1                                      # first point with the arrival sign
        assert np.isclose(arr.initial.iloc[0], ta[g]) and ta[g] > 0
        assert abs(arr.residual.iloc[0]) < 1e-9

        times, _ = write_lows(lows)
        mlat, mlon = write_labels(lows, times)
        run(terms, lows, f"{tmp}/d", "--buffer-km", "250")
        ov = pd.read_csv(f"{tmp}/d_overlap.csv")
        ovn = ov[ov.kind == "net"]
        # an interval overlaps when either end lies in a mask cell (nearest cell centre within the mask's range)
        x = truth["lon"]
        cell = np.rint((x + 360 - 0.0) / 0.5) * 0.5 - 360
        in_end = (cell >= mlon.min() - 1e-9) & (cell <= mlon.max() + 1e-9)                 # lat 47 lies in 46-48
        either = np.r_[False, in_end[1:] | in_end[:-1]]
        expect = {p: np.nansum(np.where(either, truth[k], 0)) for p, k in (("diabatic", "diab"), ("advection", "adv"))}
        for p in expect:
            got = ovn[(ovn.process == p) & (ovn.overlap == "column")].K.sum()
            assert np.isclose(got, expect[p]), (p, got, expect[p])
            assert np.isclose(ovn[(ovn.process == p) & (ovn.overlap == "3d")].K.sum(), 0.0)
        assert np.isclose(expect["diabatic"], np.nansum(truth["diab"]))                     # the source lies under the low
        bl = pd.read_csv(f"{tmp}/d_overlap_by_low.csv")
        assert list(bl.low) == [7] and np.isclose(bl.diabatic_column.iloc[0], expect["diabatic"])
        # 250 km buffer: ends within 250 km of the footprint's cells (47 N: 0.5 deg lon = 38 km), counted directly
        km_per_deg = np.pi / 180 * 6371 * np.cos(np.deg2rad(47))
        gap = np.where(x < mlon.min(), mlon.min() - x, np.where(x > mlon.max(), x - mlon.max(), 0)) * km_per_deg
        near = gap <= 250 + 1e-6
        near_iv = np.r_[False, near[1:] | near[:-1]] & ~either
        got = ovn[(ovn.process == "advection") & (ovn.overlap == "<250km")].K.sum()
        assert np.isclose(got, np.nansum(np.where(near_iv, truth["adv"], 0)), rtol=0.05), got
        # flank in units of r_max: low 7 has r = 500 km (median of 400 and 600), so 0.5 r and 1 r = 250 and 500 km
        run(terms, lows, f"{tmp}/k", "--buffer-km", "250", "500")
        run(terms, lows, f"{tmp}/r", "--buffer-r", "0.5", "1")
        ok = pd.read_csv(f"{tmp}/k_overlap.csv").K.values
        orr = pd.read_csv(f"{tmp}/r_overlap.csv")
        assert np.allclose(orr.K.values, ok) and {"<0.5r", "<1r"} <= set(orr.overlap)
        # flank = within r_half (median 1100 km) of the centre (50 N, 20 W), outside the column, at the same time
        run(terms, lows, f"{tmp}/h", "--flank", "r_half")
        oh = pd.read_csv(f"{tmp}/h_overlap.csv").query("kind == 'net'")
        assert set(oh.overlap) == {"3d", "column", "<r_half", "outside"}
        dc = s07.RE_KM * np.arccos(np.clip(np.sin(np.deg2rad(50)) * np.sin(np.deg2rad(47)) + np.cos(np.deg2rad(50))
                                           * np.cos(np.deg2rad(47)) * np.cos(np.deg2rad(x + 20)), -1, 1))
        within = dc < 1100
        flank_iv = np.r_[False, within[1:] | within[:-1]] & ~either
        for p, k in (("advection", "adv"), ("diabatic", "diab")):
            assert np.isclose(oh[(oh.process == p) & (oh.overlap == "<r_half")].K.sum(), np.nansum(np.where(flank_iv, truth[k], 0)))
            assert np.isclose(oh[(oh.process == p) & (oh.overlap == "column")].K.sum(), expect[p])
        global THETA
        THETA = 320.0
        os.remove(f"{terms}/lagrangian_terms_{ARRIVAL:%Y%m%d_%H}.nc")
        write_terms(terms)
        run(terms, lows, f"{tmp}/e", "--buffer-km", "250")
        ovn = pd.read_csv(f"{tmp}/e_overlap.csv").query("kind == 'net'")
        assert np.isclose(ovn[(ovn.process == "diabatic") & (ovn.overlap == "3d")].K.sum(), expect["diabatic"])
        os.remove(f"{lows}/lows_labels.nc")

        times, lon = write_lows(lows, moving=True)
        st = s07.load_lows(lows)
        mid = s07.LowsInTime(st).at(times[10] + pd.Timedelta("3h"))
        assert np.isclose(mid[0][0], ((lon[10] + 0.5 + 180) % 360) - 180) and np.isclose(mid[2][0], 500.0)
        assert s07.LowsInTime(st).at(times[-1] + pd.Timedelta("12h"))[0].size == 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    threading.Thread(target=watchdog, daemon=True).start()
    test_all()
    unit = 1e9 if sys.platform == "darwin" else 1e6
    print(f"passed (peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / unit:.2f} GB)")
