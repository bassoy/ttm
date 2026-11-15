# Placement: spread or compact when T < P

Question: where do the threads of a split with T < P threads run, and is spread or compact faster?

- `placement.cpp` samples on which CPUs the threads of one case-8 ttm run, for T = P/2 and P/4. `results/yoga/result.txt` is its run on the laptop.
- `place.py` pairs every compact measurement of splits.cpp with the spread one of the same configuration.
- `jobs/hpc2/run-place.sh` ran v4a on all 32 cores of hpc2, every split below 32 threads with both placements. `monitor-place.sh` logged the load meanwhile.
- `jobs/hpc2/run-place-first.sh` repeated it with the tensors on the node of the main thread (`DATA=first`). That run was stopped after 16 minutes. `result-hpc2-32-v4a-place-first-cold.csv` therefore ends without a footer and is not evaluated.
- `jobs/hpc2/run-place-first-warm.sh` ran it again in full with `DATA=first` and `WARM=1`, from 2026-11-15 19:18 to 22:43. `result-hpc2-32-v4a-first-warm-cold.csv` holds the result, `result-hpc2-32-v4a-first-warm-monitor.log` the load. Other processes took more than 5 % of a CPU in 6 of 615 samples.

Finding: compact is 12 % faster at 2 threads and 10 % slower at 16. The oracle gains 0.4 % from compact.
With the tensors on the node of the main thread, compact is 19 % faster at 16 threads and 42 % at 2, but every configuration with T >= 2 is 10-14 % slower than with spread data.
The oracle then loses 16 % against the oracle with spread data (v4warm), and compact wins only 2 % back. Only T = 1 gains from local data, by 12 %.
The details are in the papers repo, `2027-iccs-ttm/misc/notes.md`, section "Platzierung und Datenlage".

The splits.cpp jobs ran against the old layout, with everything under `splits/`.
