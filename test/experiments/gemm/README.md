# gemm surface: the compute bound of ttm

Question: how fast can one gemm of shape M x K x N run with T BLAS threads? How fast can all cores run single-threaded gemm side by side?

- `gemm.cpp` measures the cold surface GFLOP/s(M, K, N, T) (`cold`). With `throughput`, every core runs one single-threaded gemm on its own operands at the same time. That bounds par-loop.
- `run.sh` builds it with AOCL in the tensor image. `gemm_surface.py` summarises a surface and compares libomp with libgomp.
- `jobs/hpc2/run-gemm-queue.sh` measured the surface with libomp and libgomp. The throughput ran in `../repro/jobs/hpc2/run-tests.sh`.
- `results/hpc2/` holds both surfaces, the throughput and the table `result-hpc2-32-gemm.md`. `gemm-hpc2-32-libomp-0-31.csv` and `-0-63.csv` repeat the libomp surface with cpus 0-31 and 0-63, from `../repro/jobs/hpc2/run-slow-1xT.sh`.

Finding on hpc2 (2 x EPYC 9124, 32 cores): one gemm reaches at most 1552 GFLOP/s. 32 single-threaded gemm side by side reach 1618 GFLOP/s.
A single gemm runs as fast with cpus 0-31 as with 0-63, 0.97-0.99 per thread count. The slow 1 x T of splits.cpp with 0-31 therefore does not come from one gemm alone.
The details are in the papers repo, `2027-iccs-ttm/misc/notes.md` and `messaufbau.md`.

The jobs ran against the old layout, with gemm.cpp and run-gemm.sh under `splits/`.
