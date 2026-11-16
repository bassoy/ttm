# Cold measurement: how to flush the caches

Question: does the way flush.h empties the caches before a timed call change the results?

- `flush.h` empties the caches before a timed call. splits.cpp, gemm.cpp and teams.cpp include it, and `FLUSH` (write, read, evict, both) selects the variant.
- `flush_compare.py` compares the variants over several rounds on the same problems.
- `jobs/hpc2/flush-hpc2.sh` ran three rounds of all four variants on each socket of hpc2.
- `results/hpc2/` and `results/yoga/` hold the raw runs and their tables. `results/yoga/result-yoga-4-flush/sub.csv` is the problem subset of both runs.

Finding: the variant changes the spread within a run. It changes neither the medians nor the winners nor the gain over the corners.
The details are in the papers repo, `2027-iccs-ttm/misc/notes.md`, section "Wiederholbarkeit und Cache-Flush".

The jobs ran against the old layout, with everything under `splits/`.
