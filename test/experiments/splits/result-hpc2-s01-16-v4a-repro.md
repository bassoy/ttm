# Reproducibility: v4a on socket 0 and socket 1 of hpc2

hpc2 (2x AMD EPYC 9124), both runs at the same time, socket 0 on cpus 0-15 and socket 1 on cpus 16-31,
AOCL with libomp, cold with the writing flush, at least 10 calls and for short calls up to 50 until 0.2 s.
The problems of v4a (the hpc2 half of v4), every split and for work below 2 GFLOP also fewer threads.
`result-hpc2-s01-16-v4a-monitor.log` logged every 20 s who was logged in and how much CPU other users took.

```
repro.py result-hpc2-s0-16-v4a-cold.csv result-hpc2-s1-16-v4a-cold.csv result-hpc2-32-v4a-cold.csv
```

result-hpc2-s0-16-v4a-cold.csv against result-hpc2-s1-16-v4a-cold.csv: 15997 common points (15997 and 15997 measured)

| call duration | points | geo-mean b / a | within 5 % | within 10 % |
|---|---|---|---|---|
| < 0.1 ms | 1271 | 1.044 | 65% | 90% |
| 0.1-1 ms | 4289 | 1.019 | 78% | 88% |
| 1-10 ms | 5943 | 1.013 | 82% | 90% |
| >= 10 ms | 4494 | 0.993 | 83% | 90% |
| all | 15997 | 1.011 | 80% | 90% |


Problems 742: same winner 84%; the winner of a reaches in b a geo-mean efficiency of 0.984, worst 5 % 0.901; oracle time b / a 1.011
Gain of the oracle over the better corner at P = 16 in a: 1.039 over 742 problems
Gain of the oracle over the better corner at P = 16 in b: 1.035 over 742 problems

result-hpc2-32-v4a-cold.csv with P = 32: 742 problems in common
  oracle at 16 cores / oracle at 32 cores: geo-mean 1.121, 37% of the problems are faster on 16 cores
  gain of the oracle over the better corner at P = 32: 1.299

## Findings

- 80 % of all points agree within 5 % and 90 % within 10 % between the sockets. Socket 1 is 4 % slower for calls
  below 0.1 ms and equal for calls above 10 ms.
- 84 % of the problems have the same winner. The winner of socket 0 reaches 98 % of the best time on socket 1,
  95 % of the problems at least 90 %.
- On one socket the oracle gains only 4 % over the better corner, on both sockets 30 %.
- Both sockets are on average 12 % faster than one, but 37 % of the problems run faster on one socket.
  The 32-core run places fewer threads with spread over both sockets, so placement on one socket is a
  configuration of its own that the space does not contain yet.
- One other user stayed logged in the whole time with no load. Other processes took more than 5 % of a CPU
  in 3 of 298 samples (monitoring checks and a shell).
