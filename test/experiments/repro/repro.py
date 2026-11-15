#!/usr/bin/env python3
"""Checks whether two cold runs of the same problems agree, e.g. socket 0 against socket 1.

Per measurement point it compares the medians, per problem the best configuration (oracle).
With a third file measured on more cores it also reports what the extra cores gain over the oracle
of the first run and how much the oracle gains over the old corners par-loop P x 1 and par-blas 1 x P.

Usage: repro.py a.csv b.csv [more-cores.csv]
"""
import csv
import math
import statistics
import sys
from collections import defaultdict


def load(path):
    out = {}
    for r in csv.DictReader(l for l in open(path) if not l.startswith('#')):
        if r['status'] == 'measured':
            out[(r['shape'], r['q'], r['m'], r['fused'], r['loop'], r['blas'], r['chunks'], r.get('place') or 'spread')] = float(r['median_ms'])
    return out


def geo(xs):
    return math.exp(sum(map(math.log, xs)) / len(xs))


def by_problem(run):
    probs = defaultdict(dict)
    for key, t in run.items():
        probs[key[:3]][key[3:]] = t
    return probs


def duration(ms):
    return '< 0.1 ms' if ms < 0.1 else '0.1-1 ms' if ms < 1 else '1-10 ms' if ms < 10 else '>= 10 ms'


def corners(cfgs, P):
    return [t for (f, loop, blas, c, place), t in cfgs.items() if int(loop) * int(blas) == P and (loop == '1' or blas == '1')]


def main(a_path, b_path, more=None):
    a, b = load(a_path), load(b_path)
    common = sorted(set(a) & set(b))
    print(f"{a_path.split('/')[-1]} against {b_path.split('/')[-1]}: {len(common)} common points "
          f"({len(a)} and {len(b)} measured)\n")

    print("| call duration | points | geo-mean b / a | within 5 % | within 10 % |")
    print("|---|---|---|---|---|")
    groups = defaultdict(list)
    for k in common:
        groups[duration(a[k])].append(b[k] / a[k])
    for d in ['< 0.1 ms', '0.1-1 ms', '1-10 ms', '>= 10 ms']:
        r = groups[d]
        if r:
            print(f"| {d} | {len(r)} | {geo(r):.3f} | {sum(abs(math.log(x)) < math.log(1.05) for x in r) / len(r):.0%} "
                  f"| {sum(abs(math.log(x)) < math.log(1.1) for x in r) / len(r):.0%} |")
    allr = [b[k] / a[k] for k in common]
    print(f"| all | {len(allr)} | {geo(allr):.3f} | {sum(abs(math.log(x)) < math.log(1.05) for x in allr) / len(allr):.0%} "
          f"| {sum(abs(math.log(x)) < math.log(1.1) for x in allr) / len(allr):.0%} |")

    pa, pb = by_problem({k: a[k] for k in common}), by_problem({k: b[k] for k in common})
    same, eff, oracle = 0, [], []
    for p in pa:
        wa = min(pa[p], key=pa[p].get)
        wb = min(pb[p], key=pb[p].get)
        same += wa == wb
        eff.append(pb[p][wb] / pb[p][wa])                 # the winner of a, measured in b
        oracle.append(pb[p][wb] / pa[p][wa])
    eff.sort()
    print(f"\nProblems {len(pa)}: same winner {same / len(pa):.0%}; the winner of a reaches in b a geo-mean efficiency of "
          f"{geo(eff):.3f}, worst 5 % {eff[len(eff) // 20]:.3f}; oracle time b / a {geo(oracle):.3f}")

    P = max(int(k[4]) * int(k[5]) for k in common)
    for name, probs in (('a', pa), ('b', pb)):
        g = [min(corners(c, P)) / min(c.values()) for c in probs.values() if corners(c, P)]
        print(f"Gain of the oracle over the better corner at P = {P} in {name}: {geo(g):.3f} over {len(g)} problems")

    if more:
        m = by_problem(load(more))
        Pm = max(int(k[1]) * int(k[2]) for cfgs in m.values() for k in cfgs)
        both = [p for p in pa if p in m]
        gain = [min(pa[p].values()) / min(m[p].values()) for p in both]
        print(f"\n{more.split('/')[-1]} with P = {Pm}: {len(both)} problems in common")
        print(f"  oracle at {P} cores / oracle at {Pm} cores: geo-mean {geo(gain):.3f}, "
              f"{sum(g < 1 for g in gain) / len(gain):.0%} of the problems are faster on {P} cores")
        g = [min(corners(m[p], Pm)) / min(m[p].values()) for p in both if corners(m[p], Pm)]
        print(f"  gain of the oracle over the better corner at P = {Pm}: {geo(g):.3f}")


if __name__ == '__main__':
    main(*sys.argv[1:])
