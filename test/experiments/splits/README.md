# Configuration space of LoG-ttm

Question: how much does the whole configuration space gain over the corners par-loop and par-blas and over the dissertation? The space covers the split P_loop x P_blas, the number of fused modes, cases 6/7, T <= P and the placement.

- `splits.cpp` measures every configuration of a problem, cold, and prints one CSV line per point. `WARM`, `PLACE`, `DATA`, `FLUSH` and `TMIN` control the measurement, as the header of the file explains.
- `run.sh` builds it with AOCL in the tensor image and runs it on a taskset list.
- `sets/` holds the problem sets v2 to v5 and s. `cover.py` generates them, and `s-alias.csv` maps every candidate of s to its measured problem.
- `analyze.py`, `cells.py`, `constellation.py` and `blas_scaling.py` evaluate result files. Their headers state the use.

Jobs:
- `jobs/hpc2/`: grid and SDR (`run-all.sh`, `run-cold.sh`), v2 and v3 (`run-v23.sh`), v4a with cpus 0-63 (`run-v4a.sh`), and v4warm with cpus 0-31 and warm teams (`run-v4warm.sh` with `monitor-v4warm.sh`).
- `jobs/hpc3/run-v4b.sh`: the second half of v4. `sets/v4a.csv` and `sets/v4b.csv` are the two halves.
- `jobs/epyc9354/slurm.sh`: the set s on a whole EPYC 9354 node of the cluster. It also measures teams, STREAM and the gemm surface on the same node. `~/slurm/iccs27/epyc9354/splits.sh` on the cluster links to it.

Results:
- `results/hpc2/` holds the hpc2 runs and their tables. `result-hpc2-32-v4-warm-cold.csv` is the basis for the paper.
- `results/hpc3/` holds v4b.
- `results/hpc23/` holds v4a and v4b together. Both halves ran with cpus 0-63 and without `WARM`, so they overstate the gain over par-loop.

Finding of v4warm on hpc2, m >= 2, time-weighted: the oracle is 1.32 times faster than the dissertation and 1.05 times faster than the better corner. Where L < P the gain is 1.35 times (geometric mean 2.18).
The details are in the papers repo, `2027-iccs-ttm/misc/notes.md`, section "2026-11-15: v4warm, Schranken und Drift".

The jobs under hpc2 and hpc3 ran against the old layout, with the problem sets directly under `splits/`.
