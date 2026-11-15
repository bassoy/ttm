# Selection rule

Question: can a rule pick the configuration from what the plan knows before running, close to the oracle?

- `rule.py` fits the rule on one result file of splits.cpp and checks it against the oracle on others. The rule picks the number of fused modes, the threads T, the split P_loop x P_blas and the chunks of cases 6 and 7.
- `results/result-rule-v1.md` holds rule v1. It was fitted on v4a of hpc2 and checked on v4b of hpc3 and on the SDR set. These runs were cold and without `WARM`, and all m were counted, also m = 1.

The rule and its next version are described in the papers repo, `2027-iccs-ttm/misc/regel.md`.
