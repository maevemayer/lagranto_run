"""python test_colindex2_cmip7.py   (under 1 GB, about a minute; stops itself at 2 GB)

colindex2_cmip7.py from zg files to tables, on made-up fields: a cut-off low that moves over the North Atlantic, one over the
Pacific (must not reach the Atlantic tables) and an open trough. Uses colindex2 and torch if they are installed. Without them:
the colindex2 source folder in COLINDEX2_SRC with a small numpy stand-in for torch, so the detection and tracking code is the
real one either way."""
import importlib
import os
import resource
import shutil
import sys
import tempfile
import threading
import time
import types

import numpy as np
import pandas as pd
import xarray as xr

TMP = os.path.realpath(tempfile.mkdtemp())
MODEL = "CNRM-ESM2-1e_esm-hist_r6i1p1f1"
os.environ.update(ZG_ROOTS=f"{TMP}/empty:{TMP}/pool", EVENT_ROOTS=f"{TMP}/runs", WORK=f"{TMP}/work", OUT=f"{TMP}/out",
                  EVENT_CSV=f"{TMP}/series")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def watchdog(limit_gb=2.0):
    while True:
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6) > limit_gb:
            print(f"stopped: more than {limit_gb} GB", flush=True)
            os._exit(1)
        time.sleep(0.1)


def numpy_torch():
    """The part of torch that colindex2 uses, on numpy arrays (float32 as torch's default)."""
    t = types.ModuleType("torch")

    class Tensor(np.ndarray):
        def to(self, device=None, dtype=None):
            return self if dtype is None else self.astype(dtype)
        view = lambda self, *s: wrap(np.reshape(self, s))
        cpu = clone = lambda self: wrap(np.array(self))
        numpy = lambda self: np.asarray(self)
        float = lambda self: self.astype("float32")
        t = lambda self: self.T
        unsqueeze = lambda self, d: wrap(np.expand_dims(self, d))
        clamp = lambda self, a, b: wrap(np.clip(self, a, b))
        masked_fill = lambda self, m, v: wrap(np.where(m, v, self).astype(self.dtype))

        def sum(self, dim=None, **k):
            return wrap(np.asarray(self).sum(axis=dim if dim is not None else k.get("axis")))

        def max(self, dim=None, **k):
            a = np.asarray(self)
            return a.max() if dim is None else types.SimpleNamespace(values=wrap(a.max(dim)), indices=wrap(a.argmax(dim)))

        def min(self, dim=None, **k):
            a = np.asarray(self)
            return a.min() if dim is None else types.SimpleNamespace(values=wrap(a.min(dim)), indices=wrap(a.argmin(dim)))

    def wrap(a):
        a = np.asarray(a)
        return (a.astype("float32") if a.dtype == np.float64 else a).view(Tensor)

    def topk(x, k, dim=1, largest=True):
        x = np.asarray(x)
        key = -x if largest else x
        i = np.argpartition(key, k, axis=1)[:, :k]
        i = np.take_along_axis(i, np.argsort(np.take_along_axis(key, i, 1), axis=1, kind="stable"), 1)
        return wrap(np.take_along_axis(x, i, 1)), wrap(i)

    def cdist(a, b, p=2):
        return wrap(np.sqrt(np.clip(2 - 2 * (np.asarray(a) @ np.asarray(b).T), 0, None)))          # unit vectors

    for name in "ravel deg2rad rad2deg cos sin isnan arccos arctan2 remainder abs sqrt ones_like reshape".split():
        setattr(t, name, lambda *a, _f=getattr(np, name), **k: wrap(_f(*a, **k)))
    t.atan2 = t.arctan2
    t.float, t.int, t.bool, t.nan = np.float32, np.int32, np.bool_, np.nan
    t.device, t.set_grad_enabled, t.set_num_threads, t.from_numpy = str, lambda x: None, lambda n: None, wrap
    t.tensor = lambda x, dtype=None, device=None: wrap(np.array(x, dtype or "float32"))
    t.Tensor = lambda x: wrap(np.array(x, "float32"))
    t.zeros = lambda *s, dtype=np.float32, device=None: wrap(np.zeros(s[0] if isinstance(s[0], tuple) else s, dtype))
    t.arange = lambda n, device=None: wrap(np.arange(n))
    t.where = lambda c, a, b: wrap(np.where(c, a, b))
    t.isclose = lambda a, b, atol=1e-8: wrap(np.isclose(a, b, atol=atol))
    t.stack = lambda x, dim=0: wrap(np.stack(x, axis=dim))
    t.sum = lambda x, dim=None: wrap(np.asarray(x).sum(axis=dim))
    t.nanmean = lambda x, dim=None: wrap(np.nanmean(np.asarray(x), axis=dim))
    t.any = lambda x, dim=None: wrap(np.asarray(x).any(axis=dim)) if dim is not None else bool(np.asarray(x).any())
    t.min = lambda x, dim: (wrap(np.asarray(x).min(dim)), wrap(np.asarray(x).argmin(dim)))
    t.mm = lambda a, b: wrap(np.asarray(a) @ np.asarray(b))
    t.meshgrid = lambda *x, indexing="ij": [wrap(a) for a in np.meshgrid(*[np.asarray(v) for v in x], indexing=indexing)]
    t.topk, t.cdist = topk, cdist
    t.linalg = types.SimpleNamespace(eigh=lambda h: tuple(wrap(a) for a in np.linalg.eigh(np.nan_to_num(np.asarray(h)))))
    return t


def get_colindex2():
    try:
        import colindex2  # noqa: F401
        return "installed colindex2 and torch"
    except ImportError:
        pass
    source = os.environ.get("COLINDEX2_SRC", os.path.expanduser("~/Desktop/colindex2_src"))
    sys.modules["torch"] = numpy_torch()
    package = types.ModuleType("colindex2")                      # only what is used, not its plotting and command line
    package.__path__ = [source]
    sys.modules["colindex2"] = package
    package.Detect = importlib.import_module("colindex2.colindex2").Detect
    package.Track = importlib.import_module("colindex2.tracking_overlap2").Track
    return f"colindex2 from {source}, numpy stand-in for torch"


DAYS = pd.date_range("1991-07-12", "1991-07-24")
EVENT = pd.Timestamp("1991-07-18")


def low_position(day):
    return -51 + 4.0 * (day - DAYS[0]).days, 45.0                # moves 4 degrees east per day; never midway between points


def field(level, lat, lon):
    """(time, lat, lon) zg in m: height falling towards the pole, two closed lows and an open trough."""
    la, lo = lat[:, None], lon[None, :]
    base, depth = {500: (6000, 330), 300: (9900, 600), 250: (11100, 600)}[level]
    out = []
    for day in DAYS:
        z = base - 10.0 * np.clip(la, 0, None) + 0 * lo
        x, y = low_position(day)
        for px, py, share, size in ((x, y, 1.0, 1200), (189, 45, 1.0, 1200), (71, 45, 0.28, 1100)):
            d = 6371 * np.arccos(np.clip(np.sin(np.deg2rad(la)) * np.sin(np.deg2rad(py)) + np.cos(np.deg2rad(la))
                                         * np.cos(np.deg2rad(py)) * np.cos(np.deg2rad(lo - px)), -1, 1))
            z = z - share * depth * np.exp(-(d / size) ** 2)
        out.append(z)
    return np.array(out, "float32")


def write_input():
    lat, lon = -88.9 + 1.4 * np.arange(128), np.arange(256) * 360 / 256
    stamps = DAYS + pd.Timedelta(hours=12)                       # a daily mean is stamped in its middle
    base = f"{TMP}/pool/CMIP/CNRM-CERFACS/CNRM-ESM2-1e/esm-hist/r6i1p1f1/glb/day/zg"
    one, many = f"{base}/tavg-500hPa-hxy-air/g105/latest", f"{base}/tavg-p19-hxy-air/g105/latest"
    os.makedirs(one)
    os.makedirs(many)
    c = {"time": stamps, "lat": lat, "lon": lon}
    tail = "day_glb_g105_CNRM-ESM2-1e_esm-hist_r6i1p1f1"
    xr.Dataset({"zg": (("time", "lat", "lon"), field(500, lat, lon))}, c).to_netcdf(
        f"{one}/zg_tavg-500hPa-hxy-air_{tail}_19500101-20211231.nc")
    plev = [50000.0, 30000.0, 25000.0]
    xr.Dataset({"zg": (("time", "plev", "lat", "lon"), np.stack([field(int(p / 100), lat, lon) for p in plev], 1))},
               {**c, "plev": plev}).to_netcdf(f"{many}/zg_tavg-p19-hxy-air_{tail}_19500101-20211231.nc")
    os.makedirs(f"{TMP}/series")
    days = pd.date_range("1991-05-01", "1991-09-30")             # hotter in September, which is not JJA
    t = pd.Series(20.0, days, name="tasmax_box_land_C")
    t[EVENT], t["1991-09-02"] = 30.0, 40.0
    t.to_csv(f"{TMP}/series/{MODEL}_box_tasmax_land.csv")


def test_all():
    print(get_colindex2())
    import colindex2_cmip7 as m
    write_input()
    m.LAT, m.LON, m.SEASON = np.arange(0, 88.1, 4), np.arange(0, 360, 4.0), ("07-12", "07-24")      # coarse, quick
    member = ["--member", "r6i1p1f1", "--memory-gb", "0.05"]
    names = ("CNRM-ESM2-1e", "esm-hist", "r6i1p1f1")
    m.main(["scan", *member])
    assert m.events(*names) == {1991: EVENT}                     # before any run folder exists
    for name, good in (("1991-07-18", True), ("1991-07-13", False)):
        os.makedirs(f"{TMP}/runs/{MODEL}/{name}")
        try:
            assert m.events(*names) == {1991: EVENT} and good
        except SystemExit:
            assert not good                                      # a folder of another day must stop
    os.rmdir(f"{TMP}/runs/{MODEL}/1991-07-13")
    found = m.sources("CNRM-ESM2-1e", "esm-hist", "r6i1p1f1", "day")
    assert sorted(found) == [250, 300, 500] and found[500][1] == "tavg-500hPa-hxy-air"
    assert m.choose(found, 300) == {"500": 500, "upper": 300} and m.choose({500: 0, 250: 0}, 300)["upper"] == 250
    try:
        m.choose({500: 0, 850: 0}, 300)
        raise AssertionError("no upper level must stop")
    except SystemExit:
        pass
    m.main(["prepare", *member])                                 # stops if the table changes the detections
    m.main(["run", *member, "--workers", "1"])
    out = f"{TMP}/out/{MODEL}/day"
    for level, floor in ((500, 3), (300, 10)):
        nh = pd.read_csv(f"{out}/detections_z{level}_NH.csv", parse_dates=["time"])
        na = pd.read_csv(f"{out}/detections_z{level}_NAtl.csv", parse_dates=["time"])
        tr = pd.read_csv(f"{out}/tracks_z{level}_NAtl.csv", parse_dates=["start", "end"])
        assert nh.So.min() > floor and len(na) < len(nh)
        assert (abs(nh.lon - -171) < 5).sum() == len(DAYS) and not (abs(na.lon - -171) < 5).any()   # the Pacific low
        main_track = tr.loc[tr.So_max.idxmax()]
        g = na[na.track == main_track.track]
        assert len(g) == main_track.steps == len(DAYS) and main_track.duration_h == 24 * len(DAYS)
        x = np.array([low_position(d)[0] for d in g.time])
        assert np.abs(g.lon - x).max() <= 4 and np.abs(g.lat - 45).max() <= 4
        assert (g.type == "cut-off low").all() and main_track.closed_steps == len(DAYS) and main_track.on_event_day == 1
        on_day = g[g.lag_days == 0]
        assert len(on_day) == 1 and on_day.time.iloc[0] == EVENT and abs(main_track.box_km_event_day - on_day.box_km.iloc[0]) < 1
        assert 3000 < main_track.path_km < 4200                  # 48 degrees at 45 N: 3770 km
        print(tr[["track", "start", "steps", "So_max", "ro_So_max", "closed_steps", "path_km", "box_km_min"]].round(1).to_string())
    trough = pd.read_csv(f"{out}/detections_z500_NH.csv")
    trough = trough[(abs(trough.lon - 71) < 9) & (abs(trough.lat - 45) < 12)]
    assert len(trough) and (trough.type == "trough").all() and trough.lonX.isna().all()
    assert not os.path.exists(f"{TMP}/work/{MODEL}/day/z500/work_1991")
    print(f"peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == 'darwin' else 1e6):.2f} GB")


if __name__ == "__main__":
    threading.Thread(target=watchdog, daemon=True).start()
    try:
        test_all()
        print("passed")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
