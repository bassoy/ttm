#!/usr/bin/env python3
"""Selects ttm problems (shape, q, m) that cover target cells of the configuration space.

A cell describes what the plan makes of a problem, not the tensor itself:
  case 8     calls L, FLOP per gemm call, contraction length K and rank m, for every number of fused modes r
  case 6/7   total FLOP, K and m of the one gemm that chunks may split
The candidates are tensors with first-order layout and powers of two as extents, at most 2^27 elements.

  v2  dense grid: up to --per-cell problems with distinct shapes for every cell
  v3  covering set: few shapes, every cell hit at least --cover times

  v4  stratified random sample: extents that are often not powers of two, random layouts of A,
      B in column- or row-major order, finer cells that add the total work and the shape of
      the gemm rows, and --cover random problems per cell (seed --seed)

  v5  targeted sample for the fine grid of blas_scaling.py, case 8 and m >= 2 only: cells are the BLAS speedup
      of the par-blas gemm with P threads, read from a gemm surface (--gemm), times the calls against P.
      Counts what --existing (e.g. v4.csv) already holds per cell and adds random problems until every
      reachable cell holds --target of them

  s   structured set for orders 3 to 10, the successor of the sets of the dissertation: every order, q at
      the first, second, middle, second-to-last and last position, four families that put the mass
      into the first mode, the modes before q, the modes after q or all modes but q, K and m independent
      of each other, three total sizes kept within about 20 %, extents off the powers of two. Problems with the same plan (case,
      every (rows, calls), n-bar, K, m) are measured once; --aliases maps every candidate to it

Usage: cover.py v2|v3|v4|v5|s [--aliases sets/s-alias.csv] [--per-cell 3] [--cover 2] [--seed 1] [--gemm surface.csv --existing sets/v4.csv --target 40] > problems.csv
The output lists name, extents (x-separated), q and m, for v4 also the layouts of A and B,
plus a coverage report on stderr.
"""
import random
import argparse
import itertools
import math
import sys
from collections import defaultdict

EXTENTS = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
MAX_ELEMENTS = 1 << 27
MIN_ELEMENTS = 1 << 16
RANKS = [1, 4, 16, 64, 256]


def bin_calls(L):
    return next(b for b, hi in enumerate([1, 4, 16, 64, 256, 1024, math.inf]) if L <= hi)


def bin_flop(f):
    return min(5, max(0, int(math.log10(f)) - 4))          # 1e4 .. 1e9 and above


def bin_k(k):
    return 0 if k <= 16 else 1 if k <= 128 else 2


def bin_m(m):
    return 0 if m == 1 else 1 if m <= 8 else 2 if m <= 64 else 3


def cells_of(n, q, m):
    """Cells that problem (n, q, m) reaches over all numbers of fused modes."""
    p = len(n)
    k = n[q-1]
    size = math.prod(n)
    out = set()
    if 1 < q < p:                                            # case 8 with the first-order layout
        for r in range(1, q):
            rows = math.prod(n[:r])
            calls = math.prod(n[r:q-1]) * math.prod(n[q:])
            out.add(('8', bin_calls(calls), bin_flop(2*rows*k*m), bin_k(k), bin_m(m)))
    else:                                                    # cases 6 and 7: one gemm over all other modes
        out.add(('6/7', bin_flop(2*size*m), bin_k(k), bin_m(m)))
    return out


def candidates():
    """Yields (shape, q, m, cells) for orders 3 to 5."""
    for p in (3, 4, 5):
        for n in itertools.product(EXTENTS, repeat=p):
            size = math.prod(n)
            if not MIN_ELEMENTS <= size <= MAX_ELEMENTS:
                continue
            for q in range(1, p+1):
                for m in RANKS:
                    if m > n[q-1] or size // n[q-1] * m > MAX_ELEMENTS:   # C must fit as well
                        continue
                    yield n, q, m, cells_of(n, q, m)


def plan_of(n, q, pi):
    """Case, position qh of q and the (rows, calls) per number of fused modes for layout pi (one-based)."""
    p = len(n)
    qh = pi.index(q) + 1
    ext = [n[m-1] for m in pi]                               # extents in layout order
    if p < 3:
        return '1-5', qh, []
    if qh == 1:
        return '6', qh, []
    if qh == p:
        return '7', qh, []
    return '8', qh, [(math.prod(ext[:r]), math.prod(ext[r:qh-1]) * math.prod(ext[qh:])) for r in range(1, qh)]


def bin_work(w):
    return 0 if w < 1e8 else 1 if w < 1e10 else 2


def bin_rows(rows, k):
    return 0 if rows < k else 1 if rows < 64*k else 2          # gemm rows below, near or far above K


def cells_v4(n, q, m, pi):
    case, qh, per_r = plan_of(n, q, pi)
    k, size = n[q-1], math.prod(n)
    work = 2*size*m
    if case == '8':
        return {('8', bin_calls(calls), bin_flop(2*rows*k*m), bin_k(k), bin_m(m), bin_work(work), bin_rows(rows, k))
                for rows, calls in per_r}
    if case in ('6', '7'):
        return {('6/7', bin_flop(work), bin_k(k), bin_m(m))}
    return set()


def extent(rng):
    """Log-uniform between 2 and 4096, half of them powers of two."""
    e = 2 ** rng.uniform(1, 12)
    return 2 ** round(math.log2(e)) if rng.random() < 0.5 else max(2, int(e))


def stratified(cover, seed, samples=400000):
    """Random problems until every reachable cell holds cover of them, cells visited in random order."""
    rng = random.Random(seed)
    pool = defaultdict(list)
    for _ in range(samples):
        p = rng.choice((3, 4, 5))
        n = tuple(extent(rng) for _ in range(p))
        size = math.prod(n)
        if not MIN_ELEMENTS <= size <= MAX_ELEMENTS:
            continue
        pi = list(range(1, p+1))
        if rng.random() < 0.5:
            rng.shuffle(pi)
        q = rng.randint(1, p)
        m = rng.choice([r for r in RANKS if r <= n[q-1]] + [max(1, n[q-1] // 10)])
        if size // n[q-1] * m > MAX_ELEMENTS:
            continue
        prob = (n, q, m, tuple(pi), rng.choice(('cm', 'rm')))
        for c in cells_v4(*prob[:4]):
            pool[c].append(prob)
    hits = defaultdict(int)
    chosen = {}
    cells = list(pool)
    rng.shuffle(cells)
    for c in cells:
        rng.shuffle(pool[c])
        for prob in pool[c]:
            if hits[c] >= cover:
                break
            if prob in chosen:
                continue
            chosen[prob] = cells_v4(*prob[:4])
            for cc in chosen[prob]:
                hits[cc] += 1
    return chosen


SPEEDUP_BINS = [(0, 2, '< 2'), (2, 4, '2-4'), (4, 8, '4-8'), (8, 16, '8-16'), (16, math.inf, '>= 16')]
CALL_BINS = ['L >= 4P', 'P <= L < 4P', 'only with slices', 'P/4 <= L < P', 'L < P/4']


def cell_v5(n, q, m, pi, times, P):
    """(speedup bin, calls bin) of a case-8 problem, None for other cases."""
    from blas_scaling import speedup
    case, qh, per_r = plan_of(n, q, pi)
    if case != '8':
        return None
    rows, L = per_r[-1]                      # the largest subtensors, which par-blas uses
    slices = per_r[0][1]
    s = speedup(times, P, rows, n[q-1], m)
    si = next(label for lo, hi, label in SPEEDUP_BINS if lo <= s < hi)
    if L >= 4*P:
        ci = CALL_BINS[0]
    elif L >= P:
        ci = CALL_BINS[1]
    elif slices >= P:
        ci = CALL_BINS[2]
    elif slices >= P // 4:
        ci = CALL_BINS[3]
    else:
        ci = CALL_BINS[4]
    return si, ci


def targeted(gemm, existing, target, seed, P=32, samples=400000):
    """Random problems with m >= 2 for the cells that existing leaves below target."""
    import csv
    from blas_scaling import surface
    times = surface(gemm)
    have = defaultdict(int)
    for r in csv.DictReader(open(existing)):
        n = tuple(int(e) for e in r['extents'].split('x'))
        pi = tuple(int(e) for e in r['layout'].split('x')) if r.get('layout') else tuple(range(1, len(n)+1))
        if int(r['m']) < 2:
            continue
        c = cell_v5(n, int(r['q']), int(r['m']), pi, times, P)
        if c:
            have[c] += 1
    rng = random.Random(seed)
    chosen = {}
    tried = defaultdict(int)
    for _ in range(samples):
        p = rng.choice((3, 4, 5, 6))
        n = tuple(extent(rng) for _ in range(p))
        size = math.prod(n)
        if not MIN_ELEMENTS <= size <= MAX_ELEMENTS:
            continue
        pi = list(range(1, p+1))
        if rng.random() < 0.5:
            rng.shuffle(pi)
        q = rng.randint(1, p)
        ranks = [r for r in RANKS if 2 <= r <= n[q-1]] + ([n[q-1] // 10] if n[q-1] >= 20 else [])
        if not ranks:
            continue
        m = rng.choice(ranks)
        if size // n[q-1] * m > MAX_ELEMENTS:
            continue
        c = cell_v5(n, q, m, tuple(pi), times, P)
        if c is None:
            continue
        tried[c] += 1
        prob = (n, q, m, tuple(pi), rng.choice(('cm', 'rm')))
        if have[c] < target and prob not in chosen:
            chosen[prob] = c
            have[c] += 1
    print("cells after v5 (existing + new), reachable candidates in brackets:", file=sys.stderr)
    for si in [label for *_, label in SPEEDUP_BINS]:
        print(f"  speedup {si:6}: " + "  ".join(f"{ci} {have[(si, ci)]:3} ({tried[(si, ci)]})" for ci in CALL_BINS), file=sys.stderr)
    return chosen


STRUCT_K = (4, 48, 700)
STRUCT_M = (6, 60, 1000)           # with STRUCT_K, K*m lies on both sides of the class borders (240 | 288, 2880 and 4000 | 4200);
                                   # m = 1000 reaches the compute-bound gemm (75 % of the peak needs N near 1024)
STRUCT_E = (18, 22, 26)            # total size 2^E, kept within about 20 % by struct_shape
STRUCT_C = 29                      # C has at most 2^29 elements (4 GB)


def struct_families(p, q):
    """The families that differ for this q, named by where they put the mass.

    first: the first mode only; front: all modes before q; back: all modes after q; even: all modes
    but q. A family that would equal even (back for q = 1, front for q = p) or first (front for q = 2)
    is left out."""
    fams = []
    if q > 1:
        fams.append('first')
    if 2 < q < p:
        fams.append('front')
    if 1 < q < p:
        fams.append('back')
    fams.append('even')
    return fams


def struct_extent(x, i):
    """Moves an extent off the powers of two, alternating by mode i: 2 stays 2 or becomes 3,
    4 becomes 3, larger ones become 3/4 or 5/8 of themselves."""
    if x == 2:
        return 3 if i % 2 else 2
    if x == 4:
        return 3
    return 3*x//4 if i % 2 == 0 else 5*x//8


def struct_shape(p, q, family, K, E):
    """Extents of order p with n_q = K and a total size within about 20 % of 2^E, or None.

    Every mode starts at 2 and the rest goes round-robin to the modes of the family. A family with a
    single target mode may grow it to 2^23, the others each mode to 2^13. Then struct_extent moves every
    extent but n_q off the powers of two; the family first at order 6 keeps its other modes at 2, so the
    zone with fewer calls than cores stays reachable there. Last, the modes of the family are rescaled
    one after another, smallest first, each to the integer nearest to its share of the missing factor
    that is not a power of two of 4 or more, so that the product meets 2^E."""
    e = [1]*p
    rest = E - (p - 1) - int(round(math.log2(K)))
    if rest < 0:
        return None
    others = [i for i in range(p) if i != q-1]
    target = {'first': others[:1], 'front': list(range(q-1)), 'back': list(range(q, p)), 'even': others}[family]
    cap = 23 if len(target) == 1 else 13
    for j in range(rest):
        e[target[j % len(target)]] += 1
    if max(e[i] for i in others) > cap:
        return None
    keep2 = family == 'first' and p == 6
    n = [2 if (keep2 and e[i] == 1) else struct_extent(2**e[i], i) for i in range(p)]
    n[q-1] = K
    # spread the size correction over all modes of the family, then let the largest absorb the rounding
    for k, i in enumerate(sorted(target, key=lambda i: n[i])):     # small modes first, the largest takes the rest
        want = n[i] * (2**E / math.prod(n)) ** (1 / (len(target) - k))
        n[i] = struct_nearest(min(want, 2**cap - 1))
    if not 0.8 <= math.prod(n) / 2**E <= 1.25:
        return None
    return tuple(n)


def struct_nearest(x):
    """The integer of at least 2 nearest to x in log scale that is not a power of two of 4 or more."""
    lo, hi = max(2, math.floor(x)), max(2, math.ceil(x))
    while lo > 3 and lo & (lo - 1) == 0:
        lo -= 1
    while hi > 3 and hi & (hi - 1) == 0:
        hi += 1
    return lo if abs(math.log(lo / x)) <= abs(math.log(hi / x)) else hi


def structured():
    """All candidates of the structured set s and, per distinct plan, the one problem that is measured.

    Returns (measured, aliases): measured lists (n, q, m, family, E) once per plan (case, every
    (rows, calls), n-bar, K, m); aliases maps every candidate (p, q, family, K, m, E) to the index of
    its measured problem, so figures over order and q have no holes."""
    measured, aliases, index = [], [], {}
    for p in range(3, 11):
        for q in sorted({1, 2, (p+1)//2, p-1, p}):
            for family in struct_families(p, q):
                for K in STRUCT_K:
                    for m in STRUCT_M:
                        for E in STRUCT_E:
                            n = struct_shape(p, q, family, K, E)
                            if n is None or math.prod(n)//K*m > 1 << STRUCT_C:
                                continue
                            case, _, per = plan_of(n, q, tuple(range(1, p+1)))
                            key = (case, tuple(per), math.prod(n)//K, K, m)
                            if key not in index:
                                index[key] = len(measured)
                                measured.append((n, q, m, family, E))
                            aliases.append((p, q, family, K, m, E, n, index[key]))
    return measured, aliases


def struct_name(n, q, m, family, E):
    """Name of a problem of s; the extents come first, as in v4, so the analysis scripts can read them."""
    return f"{name(n)}-{name(tuple(range(1, len(n)+1)))}-cm-s-q{q}-{family}-m{m}-E{E}"

def name(n):
    return 'x'.join(map(str, n))


def dense(per_cell):
    """Up to per_cell problems with distinct shapes for every cell, preferring small tensors."""
    chosen = {}
    shapes_in = defaultdict(set)
    for n, q, m, cells in sorted(candidates(), key=lambda c: math.prod(c[0])):
        for c in cells:
            if len(shapes_in[c]) < per_cell and n not in shapes_in[c]:
                shapes_in[c].add(n)
                chosen[(n, q, m)] = cells
    return chosen


def covering(cover):
    """Greedily picks shapes that hit the most open cell demand, keeping only their useful problems."""
    by_shape = defaultdict(list)
    for n, q, m, cells in candidates():
        by_shape[n].append((q, m, cells))
    reachable = set().union(*(cells for probs in by_shape.values() for _, _, cells in probs))
    need = {c: cover for c in reachable}
    chosen = {}
    while any(need.values()):
        def gain(n):
            hit = defaultdict(int)
            for _, _, cells in by_shape[n]:
                for c in cells:
                    hit[c] = 1
            return sum(min(need[c], 1) for c in hit)
        best = max(by_shape, key=lambda n: (gain(n), -math.prod(n)))
        if gain(best) == 0:
            break
        for q, m, cells in by_shape[best]:
            if any(need[c] > 0 for c in cells):
                chosen[(best, q, m)] = cells
                for c in cells:
                    need[c] = max(0, need[c] - 1)
        del by_shape[best]
    return chosen


def report(chosen):
    hits = defaultdict(int)
    for cells in chosen.values():
        for c in cells:
            hits[c] += 1
    shapes = {k[0] for k in chosen}
    print(f"problems {len(chosen)}, shapes {len(shapes)}, cells {len(hits)}, "
          f"cells hit once {sum(v == 1 for v in hits.values())}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('variant', choices=['v2', 'v3', 'v4', 'v5', 's'])
    ap.add_argument('--per-cell', type=int, default=3)
    ap.add_argument('--cover', type=int, default=None)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--gemm', default='../gemm/results/hpc2/gemm-hpc2-32-libomp.csv')
    ap.add_argument('--existing', default='sets/v4.csv')
    ap.add_argument('--target', type=int, default=40)
    ap.add_argument('--aliases', default=None, help='s only: also write every candidate and its measured problem to this file')
    args = ap.parse_args()
    if args.variant == 's':
        measured, aliases = structured()
        cells = set().union(*(cells_v4(n, q, m, tuple(range(1, len(n)+1))) for n, q, m, _, _ in measured))
        print(f"problems {len(measured)}, candidates {len(aliases)}, cells {len(cells)}", file=sys.stderr)
        print("name,extents,q,m,layout,b")
        for n, q, m, family, E in measured:
            print(f"{struct_name(n, q, m, family, E)},{name(n)},{q},{m},{name(tuple(range(1, len(n)+1)))},cm")
        if args.aliases:
            with open(args.aliases, 'w') as f:
                f.write("p,q,family,K,m,E,extents,measured\n")
                for p, q, family, K, m, E, n, i in aliases:
                    f.write(f"{p},{q},{family},{K},{m},{E},{name(n)},{struct_name(*measured[i])}\n")
        return
    if args.variant == 'v5':
        chosen = targeted(args.gemm, args.existing, args.target, args.seed)
        print(f"problems {len(chosen)}", file=sys.stderr)
        print("name,extents,q,m,layout,b")
        for i, (n, q, m, pi, b) in enumerate(sorted(chosen, key=lambda k: (math.prod(k[0]), k))):
            print(f"{name(n)}-{name(pi)}-{b}-v5-{i},{name(n)},{q},{m},{name(pi)},{b}")
        return
    if args.variant == 'v4':
        chosen = stratified(args.cover or 3, args.seed)
        report(chosen)
        print("name,extents,q,m,layout,b")
        for i, (n, q, m, pi, b) in enumerate(sorted(chosen, key=lambda k: (math.prod(k[0]), k))):
            print(f"{name(n)}-{name(pi)}-{b}-{i},{name(n)},{q},{m},{name(pi)},{b}")
        return
    chosen = dense(args.per_cell) if args.variant == 'v2' else covering(args.cover or 2)
    report(chosen)
    print("name,extents,q,m")
    for (n, q, m) in sorted(chosen, key=lambda k: (len(k[0]), math.prod(k[0]), k)):
        print(f"{name(n)},{name(n)},{q},{m}")


if __name__ == '__main__':
    main()
