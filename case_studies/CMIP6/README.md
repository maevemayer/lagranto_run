# CMIP6 case: LAGRANTO on CMIP6 6hrLev output (spiritx)

Same trajectories and decomposition as `June_2026`, but on model output from the ESPRI
CMIP6 mirror (`/bdd/CMIP6`):

| step | script | |
|---|---|---|
| P/S files | `prepare_cmip6.py` (`01_prepare_cmip6.slurm`) | replaces ERA5 stages 01–03 |
| 04–06 | links to `../June_2026/` | unchanged |

`prepare_cmip6.py`
- reads 6hrLev `ua, va, ps, ta` of one member;
- diagnoses ω from the continuity equation on the native grid with the validated functions of
  `tools/omega/omega_check.py` (spherical harmonics on Gaussian grids, Simmons–Burridge full levels);
- builds TCLIM from the model's own `ta` (21-day running mean per 6-h slot, centred 9-year window
  inside 1950–2014) and DTDT = ±6 h centred difference; with `TCLIM_DIR` set, the same rule on the
  ensemble-mean `ta` of several members instead (files from `ensmean_tclim.py` / `ensmean_tclim.slurm`,
  one per year; members in `TCLIM_MEMBERS`, written to `DATA_DIR/TCLIM_SOURCE.txt`);
- interpolates to a regular 1° grid 0–90N, writes P (T, U, V, OMEGA, PS) and S (THETA, TCLIM, DTDT, PS)
  files with lev = 1..N and the coefficients of those N levels.

Stage 06 runs with `GENESIS_RULE=zero` here (integration from the interpolated zero crossing of
TA, so the process terms add up to TA) and writes `origin_contributions_zerocross.nc`. For an ERA5
reference with the same rule: `GENESIS_RULE=zero sbatch ../June_2026/06_origin_contributions.slurm`
(the paper file `origin_contributions.nc`, rule hotz, stays untouched).

Regridded models: the CNRM family's output was remapped from a reduced Gaussian grid. Latitude rows
interpolated from fewer native points are reconstructed with `omega_check_cnrm.py` before ω is computed,
for `ua, va, ps`, `ta` and TCLIM. The table of those rows is made once per model by the regrid check
(`/homedata/$USER/omega_check/results/<model>/regrid/`). The `--test` log reports how much this changes T
and how well regridding it again returns the file values. EC-Earth3 has no such rows.

Every run logs the model's entry in the ω benchmark table (`tools/omega/omega_benchmark.py`) and keeps it
as `OMEGA_BENCHMARK.txt` with the P/S files. A flagged model still runs.

**Exception: IPSL-CM6A (LMDZ) models are excluded** (8 Dec 2026) and `prepare_cmip6.py` stops for them.
Their 6hrLev winds are two-point averages of the C-grid winds, which removes the 2Δx scales that narrow
ascent bands live at; the diagnosed ω fails the gridded check even with `--deriv lmdz` (r 0.59/0.71/0.80 at
925/850/500 hPa against 6hrPlev `wap`, JJA 2020). `ALLOW_LMDZ_OMEGA=1` runs them anyway, for tests only.

Not yet supported: noleap/360-day calendars.

## Run

```bash
cd ~/code/lagranto_run/case_studies/CMIP6
./submit_cmip6.sh --test      # one time step + checks (ω std, T − TCLIM, PS range) in the prepcmip6 log
./submit_cmip6.sh             # prepare -> 04 -> 05 -> 06
./submit_cmip6.sh --from-04   # P/S files already there: 04 -> 05 -> 06
```

Model, member, dates, grid: `config.sh` or exported variables, e.g.
`TRAJ_START=2005-08-01 TRAJ_END=2005-08-03 ./submit_cmip6.sh`.
Output: `/scratchx/$USER/lagranto_run/CMIP6/<model>_<exp>/<TRAJ_START>/` and the same path on `/homedata`.

## CMIP7 (`/bdd/CMIP7`)

Same chain, only the file search differs (`tools/omega/cmip7_paths.py`): CMIP7 keeps the files under
`<activity>/<institution>/<source>/<experiment>/<member>/<region>/<freq>/<var>/<branding>/<grid>/<version>/`
(version `latest`, `v<date>` or `files/d<date>`), and the CMIP6 table `6hrLev` becomes `6hr` with an
instantaneous all-model-level branding `tpt-al-hxy-*`. ps is read from the ua files when there is no separate
6hr ps. `CMIP_ERA=7` switches it on; the model name is the CMIP7 source_id, and runs go to `CMIP7/<model>_<exp>/`.

```bash
CMIP_ERA=7 CMIP6_MODEL=CNRM-ESM2-1e CMIP6_EXP=esm-hist CMIP6_MEMBER=r6i1p1f1 \
CLIM_FIRST_YEAR=1950 CLIM_LAST_YEAR=2021 TRAJ_START=2010-07-15 TRAJ_END=2010-07-17 ./submit_cmip6.sh --test
```

* CNRM-ESM2-1e (g105, 256 x 128, L91; esm-hist 1950-2021, r6i1p1f1) is handled like CMIP6 CNRM-ESM2-1:
  the regrid check runs once on the CMIP7 ua (`OMEGA_RESULTS/CNRM-ESM2-1e/regrid/`) and the rows interpolated
  from ARPEGE's reduced Gaussian grid are reconstructed before ω is diagnosed.
* ω check: CMIP7 has no instantaneous wap of CNRM-ESM2-1e, only daily means on 19 pressure levels, so the
  check is the daily one (`sbatch tools/omega/run_omega_cmip7_cnrm.slurm`: regrid check, then `--daily` with and
  without the reconstruction, JJA 2000). Its CMIP6 predecessor CNRM-ESM2-1 (ARPEGE-Climat 6.3, T127 L91) scored
  r 1.000 instantaneous after the reconstruction. The omega scripts read CMIP7 with `CMIP_ERA=7`.
* Inventory (8 Dec 2026): esm-hist r6i1p1f1 only (no scenarios); 6hr ua/va/ta/hus model levels and ps,
  day tasmax (`day/tas/tmax-h2m-hxy-u`) for the event choice, day zg and wap (p19, 500 hPa).
* CMIP7 IPSL-CM6-ESMCO2 and IPSL-CM6-ESM-INCA (LMDZ, same averaged winds) are excluded like IPSL-CM6A.
* Set `CMIP7_GRID` when a source publishes the same variable on two grids (e.g. IPSL g111 and g245).
