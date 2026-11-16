# Experiments

Each folder answers one question. Its README states the question, the files and the finding.

A folder holds the program, a `run.sh` that builds and runs it in the tensor image, and a `README.md`.
Job scripts for one machine live in `jobs/<host>/`, their results in `results/<host>/`.
The interpretation for the paper is in the papers repo, `2027-iccs-ttm/misc/notes.md`.

## Running a job on a login node

`launch.sh` and `fetch.sh` make every run repeatable. From the ttm checkout:

    test/experiments/launch.sh hpc2 calls/jobs/hpc2/run-calls.sh     # prints the run id
    test/experiments/fetch.sh hpc2 <id>                              # copies the run into calls/results/hpc2/<id>/

- `launch.sh` sends a git archive of the commit to the host, once per commit, and starts the job script there in its own run folder.
- The run folder holds `run.txt` (commit, host, start, image and the command that repeats the run), `job.sh` (the script as it ran), the results, `steps.log` and `done` at the end.
- A job script takes the sources from `T` and writes everything into `O`. It must not use other paths.
- `launch.sh hpc2 <job> <commit>` repeats an old run with the sources of that commit.
- The Slurm job `splits/jobs/epyc9354/slurm.sh` follows the same idea with `sbatch`. It writes to `$WORK/iccs27/epyc9354-<job id>/`.

Results from before 2026-11-16 lie directly in `results/<host>/`, and their job scripts in `jobs/<host>/` use fixed paths.

## The configuration space of ttm

| Folder | Question |
|---|---|
| `splits/` | How much does the whole configuration space gain over the corners par-loop and par-blas? The main measurement and its analysis. |
| `rule/` | Can a rule pick the configuration from what the plan knows before running, close to the oracle? |
| `gemm/` | How fast is one gemm of shape M x K x N with T threads? The compute bound of ttm. |
| `stream/` | Which memory bandwidth can T threads reach? The memory bound of thin gemm and of the gemv of ttv. |

## The measurement itself

| Folder | Question |
|---|---|
| `flush/` | Does the way `flush.h` empties the caches change the results? |
| `teams/` | Do short calls get slower after the flush because of the cache or the thread teams? |
| `calls/` | What does one BLAS call with T threads cost beyond its arithmetic? |
| `repro/` | Do two runs of the same problems agree, across sockets, runs and cpu sets? |
| `placement/` | Is spread or compact faster when T < P? |
| `numa/` | How much slower is ttm when one thread fills the tensors, so that all pages lie on one node? |

## Checks of the threading code

These are older single-file checks from the work on `ttm.h`, each with `run.sh` and `result.txt`.

| Folder | Question |
|---|---|
| `binding/` | Do the BLAS threads of a loop thread stay in the block of their loop thread? |
| `blas-threads/` | What does AOCL report as its thread count, and does a set count leak into later regions? |
| `nested-overhead/` | How much does an inner parallel region cost in each OpenMP runtime? |
| `variants/` | How many threads compute in each parallel variant of ttm? |
