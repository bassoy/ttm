# Memory bandwidth: the memory bound of ttm and ttv

Question: which memory bandwidth can T threads reach? This bounds the thin gemm of ttm and the gemv of ttv.

- `stream.cpp` measures read, copy and triad on three arrays far larger than all caches. It runs for 1, 2, 4, ... threads, spread and close, with the pages filled by all threads or by the measuring team.
- `run.sh` builds it in the tensor image and runs it on a taskset list.
- `results/hpc2/` holds the run on 32 cores of hpc2. It ran in `../repro/jobs/hpc2/run-tests.sh`.

Finding on hpc2: 1 thread reads 21 GB/s, 16 threads spread 240 GB/s and 32 threads 259 GB/s. Triad reaches 211 GB/s with 32 threads.
The details are in the papers repo, `2027-iccs-ttm/misc/notes.md` and `messaufbau.md`.
