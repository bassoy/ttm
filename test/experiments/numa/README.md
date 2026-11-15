# Data placement across the NUMA nodes

Question: how much slower is ttm when one thread fills the tensors, so that all pages lie on one node?

- `numa-probe.csv` lists the problems: memory-bound cases 6/7 with m = n1 and one large gemm as a control.
- `jobs/hpc2/run-numa.sh` ran them with splits.cpp on 32 cores of hpc2 with warm teams and T = 32 and 16. It ran once with `DATA=first` (filled by one thread) and once with `DATA=spread` (filled in parallel). `numastat` logged where the pages lay meanwhile.
- `results/hpc2/` holds both runs and their numastat logs.

Finding: with all pages on node 0, case 6 is 1.45-1.80 times slower, case 7 1.03-1.38 times and the large gemm 1.07 times. The pages stay on node 0 although NUMA balancing is on.
The details are in the papers repo, `2027-iccs-ttm/misc/notes.md`, section "Platzierung und Datenlage".

The job ran against the old layout, with everything under `splits/`.
