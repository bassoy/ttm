# Cache flush variants on the laptop

Laptop yoga, AMD Ryzen 7 7840HS, 4 cores (cpus 0-7 with their SMT siblings), AOCL with libomp, governor powersave on AC.
60 random small problems of v4 (`result-yoga-4-flush/sub.csv`), 537 measurement points, cold, at least 10 calls.
The four variants of `flush.h` ran interleaved in three rounds. Round 1 of `write` was disturbed
(238 s instead of 115 s at a load of 15.7), so the tables use rounds 2 and 3.
Other processes ran on the laptop at the same time, among them a pytest at 100 % of one CPU.

```
flush_compare.py write=...-r2.csv,...-r3.csv read=... evict=... both=...
```

537 measurement points in every run

| variant | spread < 0.1 ms | spread 0.1-1 ms | spread 1-10 ms | spread >= 10 ms | repeatability | level vs write | same winner |
|---|---|---|---|---|---|---|---|
| write | 59% (42) | 30% (163) | 15% (293) | 6% (39) | 2.0% | 1.000 | 62% of 60 |
| read | 59% (42) | 29% (163) | 15% (293) | 6% (39) | 1.8% | 0.970 | 73% of 60 |
| evict | 38% (42) | 19% (163) | 11% (293) | 5% (39) | 1.6% | 0.852 | 92% of 60 |
| both | 56% (42) | 25% (163) | 15% (293) | 5% (39) | 1.7% | 0.957 | 83% of 60 |

Level against `write` by call duration:

| duration | read | evict | both |
|---|---|---|---|
| < 0.1 ms | 0.861 | 0.585 | 0.823 |
| 0.1-1 ms | 0.981 | 0.798 | 0.974 |
| 1-10 ms | 0.979 | 0.915 | 0.964 |
| >= 10 ms | 0.984 | 0.978 | 0.984 |

Winners against `write`: `read` keeps 44 of 60, `evict` 42, `both` 42. The winner of `write` reaches a geo-mean
efficiency of 0.97 (read), 0.95 (evict) and 0.96 (both) under the other variant. `write` alone keeps only 62 % of
its winners between two rounds, so most of these changes are noise.

## Findings

- Dirty lines of the writing flush cost about 2 to 3 % of time and up to 14 % for calls below 0.1 ms.
  They do not explain the spread: `read` scatters as much as `write`.
- `evict` leaves everything except the operands warm: BLAS packing buffers, the OpenMP runtime, page-table
  entries and code. Short calls therefore run up to 40 % faster, and the spread falls by about a third.
- `both` keeps the operands cold and the caches clean. It scatters as much as `read`, but keeps more winners
  between rounds (83 % against 62 %).
- The run time of a campaign falls from 115 s (write) to 104 s (both) and 68 s (evict).
