# Cut-off lows and troughs for the all-TXx CMIP7 runs

`colindex2_cmip7.py` runs colindex2 (2.11.0) on the geopotential height of CNRM-ESM2-1e esm-hist, r6 and r9, for every summer
(1 May - 30 September) that has a TXx run, at 500 hPa and at the available level nearest 300 hPa. The header of the script gives
the method. Test: `python test_colindex2_cmip7.py`.

| | 500 hPa | upper level |
|---|---|---|
| lowest So, detection and tracking | 3 m/100 km (paper) | 10 m/100 km |
| `strong` = 1 | So >= 6 (paper's cut-off low threshold) | So >= 10 (all) |
| everything else | paper: r 200-2100 km, SR < 3, Do > 0, xx > 0, 7 of 8 neighbours | same |

## Order

    python colindex2_cmip7.py scan --member r6i1p1f1        # levels, frequencies and events; same for r9i1p1f1
    sbatch colindex2_cmip7.slurm prepare --member r6i1p1f1  # ONCE for both members, not while a run is active
    sbatch colindex2_cmip7.slurm run --member r6i1p1f1 --years 1950 1950 --workers 1     # time one summer first
    sbatch colindex2_cmip7.slurm run --member r6i1p1f1
    sbatch colindex2_cmip7.slurm run --member r9i1p1f1

Finished summers are kept; delete `WORK/.../z<level>/<year>.csv` to redo one.

## Output: `/homedata/$USER/colindex2_cmip7/<model>_<exp>_<member>/<freq>/`

`detections_z<level>_NH.csv` (all), `detections_z<level>_NAtl.csv` (whole tracks that enter 80 W-20 E, 20-75 N at least once),
`tracks_z<level>_NAtl.csv` (one row per such track).

Detections, from colindex2: `So` intensity (m/100 km), `ro` radius (km), `Do` depth (m), `SBG`, `SBGang` background slope and its
direction, `SR` slope ratio, `m`, `n`, `EE`, `EEang` shape, `XX` local curvature, `ex` 1 closed low / 0 open trough, `lonX`,
`latX`, `valX` the closed centre, `ID` track number within the summer, `MERGE`, `SPLIT`, `DIST`, `SPEED`, `DIR`, `DU` track duration
(h), `XS`, `QS` closed and quasi-stationary durations, `TOTDIST`, `MAX`, `MAXSo`, `exGEN`, `exLYS`.
`MERGE` / `SPLIT`: above 0 the other track's ID, -1 plain end / start, -2 another track merges in / splits off here, -3 cut by the
edge of the season, -4 end / start from colindex2 exchanging two tracks.

Added here: `track` (unique over members, years and levels), `type`, `strong`, `in_region`, `box_km` (distance to the centre of the
arrival box), `event_day` (D), `lag_days`, `in_trajectory_period` (D-20 .. D+5).

## To keep in mind

- With daily means a feature that moves fast can be split into two tracks: the circles of successive days must overlap.
- A track at the upper level only covers the time with So >= 10; weaker stages before and after are not in the tables.
- No short track is removed. `DU >= 36` gives colindex2's usual minimum.
