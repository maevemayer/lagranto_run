"""CMIP7 directory layout for omega_check.py / omega_check_cnrm.py / prepare_cmip6.py (ESPRI /bdd/CMIP7).

    <root>/<activity>/<institution>/<source>/<experiment>/<member>/<region>/<freq>/<var>/<branding>/<grid>/<version>/
    <version> = latest | v<date> | files/d<date>
    file name: <var>_<branding>_<freq>_<region>_<grid>_<source>_<exp>_<member>_<t0>-<t1>.nc

The omega and P/S code only needs {member: version directory} (version_dirs) and the newest version that
covers a period (_covering); install(oc) replaces those two functions of an omega_check module, everything
else (file reading, coefficients, omega) is unchanged. The CMIP6 table '6hrLev' maps to freq 6hr with an
instantaneous all-model-level branding (tpt-al-hxy-*); 'day' (reference wap and ua of omega_check --daily) to the
daily means on the 19 standard pressure levels (tavg-p19-hxy-*); 'fx' to time-independent fields (land mask).
Tables without a CMIP7 counterpart here (Eday, CFday, 6hrPlev, E3hrPt, ...) return no members, as a missing
table does for CMIP6.

    import omega_check_cnrm as oc, cmip7_paths
    cmip7_paths.install(oc)

or from the command line, CMIP_ERA=7 before omega_check.py / omega_check_cnrm.py (e.g. --regrid-check, --daily).

Environment: CMIP7_ROOT (default /bdd/CMIP7), CMIP7_REGION (glb), CMIP7_GRID (any; set it when a source
publishes the same variable on two grids, e.g. IPSL g111 and g245).
"""
import glob
import os

ROOT = os.environ.get("CMIP7_ROOT", "/bdd/CMIP7")
REGION = os.environ.get("CMIP7_REGION", "glb")
GRID = os.environ.get("CMIP7_GRID", "*")
TABLES = {"6hrLev": ("6hr", "tpt-al-hxy-*"),       # CMIP6 table -> CMIP7 (frequency, branding pattern)
          "day": ("day", "tavg-p19-hxy-*"),
          "fx": ("fx", "ti-u-hxy-*")}
_oc = None
_PS_NOTE = set()


def _versions(grid_dir):
    """Version directories with files under one grid directory, newest first: latest, v*, files/d*."""
    out = [os.path.join(grid_dir, "latest")] if os.path.isdir(os.path.join(grid_dir, "latest")) else []
    out += sorted(glob.glob(os.path.join(grid_dir, "v[0-9]*")), reverse=True)
    out += sorted(glob.glob(os.path.join(grid_dir, "files", "d[0-9]*")), reverse=True)
    return [d for d in out if glob.glob(os.path.join(d, "*.nc"))]


def _grid_dir(version_dir):
    parent = os.path.dirname(version_dir)
    return os.path.dirname(parent) if os.path.basename(parent) == "files" else parent


def version_dirs(model, table, var, exp="historical"):
    """{member: newest version directory} for one source/table/variable (same signature as omega_check)."""
    if table not in TABLES:
        return {}
    freq, brand = TABLES[table]
    # CMIP6_MEMBER set (prepare_cmip6.py via config.sh): only that member's folder; empty: all members, so the
    # caller can pick the first one that has every variable (one large pool has 10+ members, each scan is slow)
    member = os.environ.get("CMIP6_MEMBER") or "*"
    found = {}
    for g in sorted(glob.glob(f"{ROOT}/*/*/{model}/{exp}/{member}/{REGION}/{freq}/{var}/{brand}/{GRID}")):
        vs = _versions(g)
        if vs:
            found.setdefault(g.split("/")[-6], []).append(vs[0])     # .../<member>/<region>/<freq>/<var>/<br>/<grid>
    amb = {m: d for m, d in found.items() if len(d) > 1}
    if amb:
        m, d = next(iter(amb.items()))
        raise SystemExit(f"cmip7_paths: {model} {exp} {m} {var}: {len(d)} branding/grid choices "
                         f"({', '.join('/'.join(_grid_dir(x).split('/')[-2:]) for x in d)}); set CMIP7_GRID")
    out = {m: d[0] for m, d in found.items()}
    if not out and table == "6hrLev" and var == "ps":
        # CMOR stores ps (formula term of the hybrid levels) in every model-level file: read it from the ua
        # files, same time steps guaranteed (a separate 6hr ps, branding tpt-u-hxy-u, is not used)
        out = version_dirs(model, table, "ua", exp)
        if out and (model, exp) not in _PS_NOTE:
            _PS_NOTE.add((model, exp))
            print(f"  note: {model} {exp}: ps is read from the {freq} model-level ua files")
    return out


def _covering(dirs, start, end):
    """Members whose files overlap [start, end]: for every member the newest version that covers it."""
    out = {}
    for m, p in dirs.items():
        for v in _versions(_grid_dir(p)):
            if _oc._covers(v, start, end):
                out[m] = v
                break
    return out


def install(oc):
    """Make module oc (omega_check or omega_check_cnrm) find CMIP7 files."""
    global _oc
    _oc = oc
    oc.version_dirs = version_dirs
    oc._covering = _covering
    oc.POOL = ROOT
    oc.EXTRA_POOLS = []
    return oc
