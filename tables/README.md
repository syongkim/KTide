# Tables (v1.2.0)

Numbers behind the manuscript. Table and figure numbers refer to the
main text (Table n) and the supplemental material (Table Sn, Fig. Sn).

| File | Used for |
|------|----------|
| `rank_T1_syn_err_table.csv` | Table 4 (estimated minus generating; amplitude in 1e-2 cm, phase lag in deg) |
| `rank_T1_obs_vs_ktide_table.csv` | Table S5 (observed record, package minus K-Tide) |
| `v1.2.0/rmse_synthetic_T18.61yr.csv` | Table S3 (m, deg) |
| `v1.2.0/resolvability_cases.csv` | resolvability and record length (Table 5, Fig. 3) |
| `v1.2.0/d1_mc_summary.csv` | pair-resolution Monte Carlo (Table S4 and related figures) |
| `v1.2.0/sampling_rmse.csv`, `uv_*` | gaps, irregular sampling, vector currents (Table 6; m, m/s, deg) |
| `v1.2.0/unc_obs_t1.*` | 95% intervals on the observed record (Table S6) |
| `v1.2.0/q0_qpos_lambda_summary.json` | three sequential formulations (Table S7) |
| `v1.2.0/shared_p_*.csv` | shared versus per-cell covariance |
| `v1.2.0/archive_*` | stored model archives and gauge comparison |
| `v1.2.0/schism_*` | unstructured-mesh wetting and drying |
| `v1.2.0/fourier_band*` | Fourier bins of a window (experiment FBand) |
| `v1.2.0/io_cost_mohid.json` | file-read cost |

Tables of v1.0.0 and v1.1.0 are superseded. Their TIRA columns came from a
Python port that held the nodal factors fixed at the first sample; the
tables here use the original TIRA Fortran. The archive, mesh, and
uncertainty tables are also recomputed with the 69-constituent list.
