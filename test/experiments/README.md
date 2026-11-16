# Experiments

Each folder answers one question. Its README states the question, the files and the finding.

A folder holds the program, a `run.sh` that builds and runs it in the tensor image, and a `README.md`.
Job scripts for one machine live in `jobs/<host>/`, their results in `results/<host>/`.
The interpretation for the paper is in the papers repo, `2027-iccs-ttm/misc/notes.md`.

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
