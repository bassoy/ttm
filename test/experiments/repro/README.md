# Repeatability: do two runs of the same problems agree?

Question: does a cold run of splits.cpp repeat across sockets and across runs? Where does the drift between runs come from?

- `repro.py` compares two runs per measurement point and per problem (the oracle).
- `jobs/hpc2/run-v4a-s0.sh` and `run-v4a-s1.sh` ran v4a on socket 0 and on socket 1 at the same time. `monitor.sh` logged the load meanwhile. The comparison is in `results/hpc2/result-hpc2-s01-16-v4a-repro.md`.
- `drift.csv` lists 16 problems of v4: 8 with drift, 4 stable and 4 short ones.
- `jobs/hpc2/run-tests.sh` ran the drift problems twice each, with cpus 0-31 and 0-63. Before that it measured STREAM (`../stream/`) and the gemm throughput (`../gemm/`). `monitor-tests.sh` logged the load.
- `jobs/hpc2/run-block.sh` is the counter-check with warm teams and `KMP_BLOCKTIME=0`.
- `jobs/hpc2/run-slow-1xT.sh` probed the slow 1 x T with 0-31: the team probe with warm-up, the gemm surface on 0-31 and 0-63, and the drift problems with warm teams, once plain and twice with hot nested teams (`KMP_HOT_TEAMS_MAX_LEVEL=2`, then also `KMP_HOT_TEAMS_MODE=1`). The results are `results/hpc2/result-drift-hpc2-31-warm*.csv` and in `../teams/` and `../gemm/`.
- `jobs/hpc2/run-bind.sh` is the counter-check of `OMP_PROC_BIND=close` against `spread,close` on the drift problems, run `results/hpc2/2026-11-16-0743-run-bind/`.
- `where.cpp` prints on which CPU each thread of a split runs. It showed that 0-63 puts some threads on SMT siblings.

Findings:
- The two sockets agree within 10 % on 90 % of the points, and 84 % of the problems have the same winner.
- The drift comes from the CPU set. With 0-31 a run repeats within 0.91-1.01 per problem. With 0-63, 32 x 1 gets 1.5-1.7 times slower, while splits with few BLAS threads get about 40 % faster.
- All runs for the paper therefore use one hardware thread per core.

The details are in the papers repo, `2027-iccs-ttm/misc/notes.md` and `messaufbau.md`.
Why 1 x T is slower with 0-31 than with 0-63:
- One gemm alone runs equally fast on both sets. The gap grows with the number of gemm calls: with 1 call it is gone, with 512 calls or more 0-63 is about 2 times faster.
- Per gemm call, 1 x 2 costs 12-17 µs more than 1 x 1 with 0-31, but only 3-5 µs more with 0-63. The cost sits in the BLAS team of each call, not in the team change after the flush.
- `../calls/` finds the cause: the binding `spread,close` makes the BLAS team of 1 x T expensive. With `close` the extra cost per call drops from 12-20 µs to 1-5 µs.
- The distance between the sockets is not the cause. At T = 32 both bindings use the same 32 cores, and `spread` still costs 15 µs per call against 5 µs. The cost lies in how libomp sets up a `spread` team. The exact mechanism is not checked.
- The counter-check confirms it on the drift problems (run 2026-11-16-0743): with `close`, 1 x T needs 0.49-0.62 of the time. All other splits stay within 0.97-1.08, the oracle at 0.997.
- The measurements keep `spread,close`, so that all runs stay comparable. The effect changes the par-blas corner, not the oracle.
- Hot nested teams make nested splits up to 2 times faster, e.g. 2 x 8 0.47 and 8 x 4 0.57 of the time. 1 x 32 gets 1.35 times slower and 8 x 1 and 16 x 1 10-15 % slower. The oracle of the drift problems stays the same, 1.00-1.02.

The jobs ran against the old layout, with everything under `splits/`.
