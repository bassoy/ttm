# Calls: the cost of one BLAS call with T threads

Question: why does the split 1 x T of splits.cpp pay 12-30 µs more per gemm call with cpus 0-31 than with 0-63 on hpc2?
`../repro/README.md` narrows it down: one gemm alone runs equally fast on both sets, the gap grows with the number of calls.

- `calls.cpp` times sequences of 1000 calls on warm data and reports µs per call, back to back and right after the cache flush.
  `fork` is an empty parallel region of T threads, `gemm` the gemm of case 8 for three shapes of the drift problems.
- `run.sh` builds it with AOCL and libomp in the tensor image. `BIND` sets `OMP_PROC_BIND`, default `spread,close` as in splits.cpp.
- `jobs/hpc2/run-calls.sh` runs 12 variants on hpc2: cpus 0-31 and 0-63, `OMP_PROC_BIND` spread,close and close, `KMP_BLOCKTIME` default, 0 and infinite.
  A monitor in the same script logs the load.
- `results/hpc2/<run id>/` holds one run: one CSV per variant, `calls-<cpus>-<bind>-bt<blocktime>.csv`, with `run.txt`, `job.sh`, `steps.log` and `monitor.log`.
- `calls.py` puts the variants side by side: `calls.py results/hpc2/<run id>/calls-*.csv`.

Finding (run 2026-11-16-0733): the binding makes the difference, not the cpu set.
- With `OMP_PROC_BIND=spread,close`, as in splits.cpp, a gemm with T >= 2 BLAS threads costs 12-20 µs more per call than with T = 1.
- With `close`, as in gemm.cpp, the extra cost is 1-5 µs. 0-31 and 0-63 hardly differ.
- `KMP_BLOCKTIME=0` makes every call slower, infinite helps nothing over the default.
- In ttm the split 1 x T opens the BLAS team on the first level. That team gets `spread`, while the BLAS teams inside loop threads get `close`.
- The cost does not come from the distance between the sockets. At T = 32 both bindings use the same cores, and `spread` still costs 15.3 µs per call against 4.9 µs.
