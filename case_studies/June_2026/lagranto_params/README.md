# LAGRANTO parameter files for stage 04

`tracevars.shellscript` is copied into each run directory. Its order and scale
factors are what stage 05 reads and undoes:

| var | factor | file | stage 05 |
|---|---|---|---|
| T | 1 | P | |
| OMEGA | 100 | P | `/100` |
| THETA | 1 | S | |
| TCLIM | 1 | S | |
| TCLIM:+10HPA | 1 | S | T_clim 10 hPa below the parcel (p + 10 hPa) |
| TCLIM:-10HPA | 1 | S | T_clim 10 hPa above the parcel (p - 10 hPa) |
| DTDT | 1000000 | S | `/1e6` |

The two shifted TCLIM columns replace the old precomputed DTDP field: stage 05
computes d(T_clim)/dp along the trajectory from them (see the case README).
Change the order or a factor and you must change `05_traj_postprocess_6h.py`
with it.

Optional extra columns come after these seven and are read by their header name
(`EXTRA_SCALE` in stage 05). Currently only `Q 1000. 0 P` (specific humidity,
g/kg in the trajectory file, kg/kg in `lagrangian_terms_*.nc`): CMIP6
`prepare_cmip6.py` with `TRACE_Q=1` writes Q into the P files and the marker
`DATA_DIR/P_HAS_Q`, and stage 04 then appends that line to its run copy of this
file. If the trace with Q fails, that start time is redone without Q.

`create_startf.param` is not needed: `create_startf.sh` writes it on every call.
