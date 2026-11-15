# Cache flush variants on hpc2

hpc2 (2x AMD EPYC 9124), 16 cores per socket, socket 0 (cpus 0-15) and socket 1 (cpus 16-31) at the same time,
AOCL with libomp, cold, at least 10 calls. The 60 problems of `result-yoga-4-flush/sub.csv`, 1265 measurement
points per run. The four FLUSH variants of `flush.h` ran interleaved in three rounds per socket, 24 runs in all.
Run times per round: write 264 s, read 242 s, evict 131 s, both 250 s (`result-hpc2-16-flush/times.log`).

## Socket s0

| variant | spread < 0.1 ms | spread 0.1-1 ms | spread 1-10 ms | spread >= 10 ms | repeatability | level vs write | same winner |
|---|---|---|---|---|---|---|---|
| write | 41% (152) | 19% (565) | 8% (466) | 6% (82) | 2.6% | 1.000 | 88% of 60 |
| read | 26% (152) | 16% (565) | 11% (466) | 8% (82) | 2.6% | 0.977 | 88% of 60 |
| evict | 17% (152) | 8% (565) | 4% (466) | 7% (82) | 2.5% | 0.965 | 88% of 60 |
| both | 21% (152) | 9% (565) | 10% (466) | 9% (82) | 2.7% | 1.023 | 90% of 60 |

## Socket s1

| variant | spread < 0.1 ms | spread 0.1-1 ms | spread 1-10 ms | spread >= 10 ms | repeatability | level vs write | same winner |
|---|---|---|---|---|---|---|---|
| write | 36% (157) | 18% (563) | 8% (464) | 6% (81) | 2.6% | 1.000 | 90% of 60 |
| read | 23% (157) | 16% (563) | 12% (464) | 8% (81) | 2.7% | 0.976 | 88% of 60 |
| evict | 14% (157) | 7% (563) | 4% (464) | 7% (81) | 2.9% | 0.967 | 83% of 60 |
| both | 19% (157) | 9% (563) | 11% (464) | 8% (81) | 2.5% | 1.027 | 87% of 60 |

## Socket s0 and s1

| variant | spread < 0.1 ms | spread 0.1-1 ms | spread 1-10 ms | spread >= 10 ms | repeatability | level vs write | same winner |
|---|---|---|---|---|---|---|---|
| write | 38% (155) | 18% (563) | 8% (464) | 6% (83) | 5.1% | 1.000 | 87% of 60 |
| read | 24% (155) | 16% (563) | 12% (464) | 8% (83) | 5.5% | 0.975 | 83% of 60 |
| evict | 15% (155) | 7% (563) | 4% (464) | 7% (83) | 4.8% | 0.963 | 80% of 60 |
| both | 20% (155) | 9% (563) | 10% (464) | 8% (83) | 5.3% | 1.023 | 83% of 60 |

Level against `write` by call duration, both sockets:

| duration | read | evict | both |
|---|---|---|---|
| < 0.1 ms | 0.887 | 0.870 | 0.937 |
| 0.1-1 ms | 0.982 | 0.962 | 1.058 |
| 1-10 ms | 0.996 | 0.992 | 1.018 |
| >= 10 ms | 0.981 | 0.991 | 0.995 |

Winners against `write`: `read` and `both` keep 53 of 60, `evict` 51. The winner of `write` reaches a geo-mean
efficiency of 0.99 under every other variant, at worst 0.68 (read), 0.82 (evict) and 0.69 (both).
Gain of the oracle over the better corner at 16 cores: 1.059 (write), 1.059 (read), 1.056 (evict), 1.054 (both).

## Findings

- The variant changes the spread within a run: for calls below 1 ms `evict` halves it against `write`.
- It does not change the medians that the analysis uses: they repeat within 2.5 to 2.9 % between rounds for
  every variant, and the levels differ by at most 4 % on average.
- It does not change the conclusions: the winners agree for 85 to 88 % of the problems, the winner of `write`
  reaches 99 % under the others, and the gain over the corners stays at 5.4 to 5.9 %.
- On the laptop the differences were larger (evict 15 % faster). The server has larger caches per core and
  runs the operands from its own socket, so a warm environment matters less.
- `evict` halves the time of a campaign.
