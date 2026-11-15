# Thread teams: why short calls get slower after the cold flush

Question: is it the cache or the change of the OpenMP thread teams that makes short calls slower after the flush?

- `teams.cpp` times one tiny ttm in four sequences: back to back, after an empty parallel region of all cores, after the flush, and after the flush followed by the warm-up of `WARM=1`.
- `run.sh` builds it in the tensor image and runs it on a taskset list.
- `results/yoga/` holds the run on the 6 cores of the laptop. `results/hpc2/` holds the run on 32 cores of hpc2, from `../splits/jobs/hpc2/run-v4warm.sh`. `result-hpc2-32-warm.csv` adds the fourth column, from `../repro/jobs/hpc2/run-slow-1xT.sh`.

Finding: the change of the teams costs 9-12 µs on the laptop and 31-61 µs on hpc2. The corners P x 1 and 1 x P pay nothing.
With `WARM=1`, splits.cpp therefore runs a tiny ttm with the same configuration after each flush, before the timed call.
On hpc2 the warm-up brings 16 x 1 spread back from 44.5 to 10.1 µs. It helps compact and 16 x 2 only halfway, 93 to 44 and 106 to 88 µs. 1 x 32 and 1 x 1 stay at 41-43 and 23 µs, because their extra time after the flush is the cold data.
The details are in the papers repo, `2027-iccs-ttm/misc/messaufbau.md`.
