# Repeatability: do two runs of the same problems agree?

Question: does a cold run of splits.cpp repeat across sockets and across runs? Where does the drift between runs come from?

- `repro.py` compares two runs per measurement point and per problem (the oracle).
- `jobs/hpc2/run-v4a-s0.sh` and `run-v4a-s1.sh` ran v4a on socket 0 and on socket 1 at the same time. `monitor.sh` logged the load meanwhile. The comparison is in `results/hpc2/result-hpc2-s01-16-v4a-repro.md`.
- `drift.csv` lists 16 problems of v4: 8 with drift, 4 stable and 4 short ones.
- `jobs/hpc2/run-tests.sh` ran the drift problems twice each, with cpus 0-31 and 0-63. Before that it measured STREAM (`../stream/`) and the gemm throughput (`../gemm/`). `monitor-tests.sh` logged the load.
- `jobs/hpc2/run-block.sh` is the counter-check with warm teams and `KMP_BLOCKTIME=0`.
- `where.cpp` prints on which CPU each thread of a split runs. It showed that 0-63 puts some threads on SMT siblings.

Findings:
- The two sockets agree within 10 % on 90 % of the points, and 84 % of the problems have the same winner.
- The drift comes from the CPU set. With 0-31 a run repeats within 0.91-1.01 per problem. With 0-63, 32 x 1 gets 1.5-1.7 times slower, while splits with few BLAS threads get about 40 % faster.
- All runs for the paper therefore use one hardware thread per core.

The details are in the papers repo, `2027-iccs-ttm/misc/notes.md` and `messaufbau.md`.
Why 1 x T is slower with 0-31 than with 0-63 is still open.

The jobs ran against the old layout, with everything under `splits/`.
