#!/usr/bin/env python3
"""Compares the configurations of splits.cpp per case (shape, q, m).

old corners  the variants of the dissertation: split P x 1 or 1 x P with slices or the largest
             subtensors in case 8, one call with all threads in cases 6 and 7
inner        best split with P_loop and P_blas both above 1
middle r     best number of fused modes strictly between slices and the largest subtensors
oracle       best configuration overall

Usage: analyze.py result.csv
"""
import csv
import math
import sys
from collections import defaultdict


def load(path):
    with open(path) as f:
        lines = f.readlines()
    rows = list(csv.DictReader(line for line in lines if not line.startswith('#')))
    check_complete(rows, lines)
    rows = [r for r in rows if r.get('status', 'measured') == 'measured']
    for r in rows:
        for k in ('p', 'q', 'fused', 'm', 'calls', 'loop', 'blas', 'chunks'):
            r[k] = int(r[k])
        r['gflops'] = float(r['gflops'])
        r['spread'] = (float(r['max_ms']) - float(r['min_ms'])) / float(r['median_ms'])
    return rows


def check_complete(rows, lines):
    """Every problem needs every number of fused modes times every split, measured or pruned with a reason."""
    footer = [l for l in lines if l.startswith('# measurements=')]
    measured = sum(r.get('status', 'measured') == 'measured' for r in rows)
    pruned = sum(r.get('status', '').startswith('pruned') for r in rows)
    if footer:
        fields = dict(kv.split('=') for kv in footer[0][2:].split() if '=' in kv)
        ok = int(fields['measurements']) == measured and int(fields.get('pruned', pruned)) == pruned
        print(f"Completeness: {measured} measured and {pruned} pruned lines, the run announced "
              f"{fields['measurements']} and {fields.get('pruned', '?')}: {'ok' if ok else 'MISMATCH'}")
    else:
        print(f"Completeness: no footer, the run did not finish ({measured} measured lines)")
    cores = max(int(r['loop']) * int(r['blas']) for r in rows)
    splits = {(1 << i, cores >> i) for i in range(cores.bit_length()) if (1 << i) <= cores}
    groups = defaultdict(set)
    fused = defaultdict(set)
    for r in rows:
        key = (r['shape'], r['q'], r['m'])
        groups[key].add((int(r['fused']), int(r['loop']), int(r['blas'])))
        fused[key].add(int(r['fused']))
    missing = []
    for key, seen in groups.items():
        for f in fused[key]:
            for split in splits:
                if (f, *split) not in seen:
                    missing.append((key, f, split))
    print(f"Missing configurations: {len(missing)}" + ''.join(f"\n  {m}" for m in missing[:20]))


def coverage(rows, cores):
    """Counts the measured problems per bin of calls per core, work per call and the gemm sides K and N."""
    bins = defaultdict(set)
    for r in rows:
        if r['case'] != '8':
            continue
        lp = int(r['calls']) / cores
        lbin = '<1' if lp < 1 else '1-4' if lp <= 4 else '4-64' if lp <= 64 else '>64'
        call_flop = 2 * int(r['rows']) * int(r['k']) * int(r['n'])
        fbin = f"1e{min(9, max(3, int(math.log10(call_flop))))}"
        bins[(lbin, fbin)].add((r['shape'], r['q'], r['m'], r['fused']))
    print("\nCoverage of case 8 (problems x fused modes per bin, calls per core x FLOP per call):")
    fbins = sorted({f for _, f in bins})
    print("| L/P | " + " | ".join(fbins) + " |")
    print("|---|" + "---|" * len(fbins))
    for lbin in ('<1', '1-4', '4-64', '>64'):
        print(f"| {lbin} | " + " | ".join(str(len(bins.get((lbin, f), ()))) for f in fbins) + " |")


def best(rows):
    return max(rows, key=lambda r: r['gflops']) if rows else None


def label(r):
    if r is None:
        return '-'
    fused = f" r{r['fused']}" if r['case'] == '8' else (f" c{r['chunks']}" if r['case'] == '6/7' else '')
    return f"{r['loop']}x{r['blas']}{fused}"


def main(path):
    rows = load(path)
    cores = max(r['loop'] * r['blas'] for r in rows)
    groups = defaultdict(list)
    for r in rows:
        groups[(r['shape'], r['q'], r['m'], r['case'])].append(r)

    print(f"| shape | q | m | case | calls | old corners | inner | middle r | oracle | oracle / old |")
    print(f"|---|---|---|---|---|---|---|---|---|---|")
    gains = defaultdict(list)
    winners = defaultdict(int)
    for (shape, q, m, case), g in sorted(groups.items()):
        corner = lambda r: r['loop'] == cores or r['blas'] == cores
        if case == '8':
            fmax = max(r['fused'] for r in g)
            old = best([r for r in g if corner(r) and r['fused'] in (1, fmax)])
            middle = best([r for r in g if 1 < r['fused'] < fmax])
        elif case == '6/7':
            old = best([r for r in g if r['loop'] == 1])
            middle = None
        else:
            old = best([r for r in g if corner(r)])
            middle = None
        inner = best([r for r in g if not corner(r)])
        oracle = best(g)
        gain = oracle['gflops'] / old['gflops']
        gains[case].append(gain)
        if gain > 1.02:
            kind = ('chunks' if case == '6/7' and oracle['chunks'] > 1 else
                    'inner+middle r' if not corner(oracle) and middle is not None and oracle is middle else
                    'inner' if not corner(oracle) else
                    'middle r' if case == '8' and 1 < oracle['fused'] < max(r['fused'] for r in g) else 'other')
            winners[kind] += 1
        fmt = lambda r: '-' if r is None else f"{label(r)}: {r['gflops']:.0f}"
        print(f"| {shape} | {q} | {m} | {case} | {oracle['calls']} | {fmt(old)} | {fmt(inner)} | {fmt(middle)} | {fmt(oracle)} | {gain:.2f} |")

    print()
    print("| case | cases | geo-mean oracle / old | max | cases with gain > 2 % |")
    print("|---|---|---|---|---|")
    for case, g in sorted(gains.items()):
        geo = math.exp(sum(math.log(x) for x in g) / len(g))
        print(f"| {case} | {len(g)} | {geo:.3f} | {max(g):.2f} | {sum(x > 1.02 for x in g)} |")
    print()
    print("Winners where the oracle gains more than 2 %:", dict(winners))
    coverage(rows, cores)
    spread = sorted(r['spread'] for r in rows)
    print(f"Spread (max-min)/median: median {spread[len(spread)//2]:.3f}, 90 % {spread[int(0.9*len(spread))]:.3f}")


if __name__ == '__main__':
    main(sys.argv[1])
