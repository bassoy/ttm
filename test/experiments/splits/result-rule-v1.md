Fitted on result-hpc2-32-v4a-cold.csv (P = 32): w_thread = 1e+06 FLOP, ai = 0.5

### result-hpc2-32-v4a-cold.csv (training)
| choice | geo-mean efficiency | median | within 10 % of oracle | worst 5 % | problems |
|---|---|---|---|---|---|
| rule | 0.637 | 0.804 | 40% | 0.18 | 742 |
| dissertation (combined) | 0.561 | 0.682 | 31% | 0.13 | 742 |
| always par-loop | 0.436 | 0.517 | 14% | 0.06 | 617 (+125 ohne Messung) |
| always par-blas | 0.325 | 0.410 | 20% | 0.07 | 742 |

### result-hpc3-32-v4b-cold.csv
| choice | geo-mean efficiency | median | within 10 % of oracle | worst 5 % | problems |
|---|---|---|---|---|---|
| rule | 0.623 | 0.784 | 37% | 0.18 | 742 |
| dissertation (combined) | 0.596 | 0.765 | 35% | 0.15 | 742 |
| always par-loop | 0.460 | 0.534 | 15% | 0.09 | 631 (+111 ohne Messung) |
| always par-blas | 0.293 | 0.373 | 16% | 0.06 | 742 |

### result-hpc2-32-sdr-cold.csv
| choice | geo-mean efficiency | median | within 10 % of oracle | worst 5 % | problems |
|---|---|---|---|---|---|
| rule | 0.939 | 1.000 | 88% | 0.58 | 67 |
| dissertation (combined) | 0.885 | 1.000 | 85% | 0.52 | 67 |
| always par-loop | 0.573 | 0.578 | 37% | 0.13 | 67 |
| always par-blas | 0.470 | 0.929 | 52% | 0.05 | 67 |

