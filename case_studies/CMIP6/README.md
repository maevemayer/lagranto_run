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
  inside 1950–2014) and DTDT = ±6 h centred difference;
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
