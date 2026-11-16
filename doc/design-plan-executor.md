# Design: plan and executor for the parallel TTM

Status: steps 1 and 2 of the order of work and the decomposition of cases 6 and 7 are implemented in ttm and ttv (2026-11-13). The public interface still uses the tags.

## Implemented so far

- `detail::plan(fused_modes, q, p, na, wa, pia, nb, pib, nc, wc)` in `ttm.h` and `detail::plan(fused_modes, kernel, m, p, na, wa, pia, nb, nc, wc, pic)` in `tensor_times_vector.h`.
  `fused_modes` is r̂, the number of leading modes in the rows of the operand: 1 gives slices, 0 stands for the largest subtensor q̂−1, values outside 1 ... q̂−1 throw.
- A last plan argument `chunks` splits the one call of cases 6 and 7 into that many calls over the nn rows or columns. Chunk i covers [i·nn/chunks, (i+1)·nn/chunks). Zero chunks, more chunks than nn, or more than one chunk in another case throw.
- `detail::execute(plan, config, a, b, c)` is a function instead of an `executor` class. `config` holds `loop_threads`, `blas_threads`, `schedule` and `collapse`. A split whose product exceeds the cores throws.
- ttv has a second plan argument `kernel`: BLAS or the simple loops of `matrix_times_vector.h`.
- The tag interface is one template that maps the tags to a number of fused modes and a configuration (`fused_modes_of`, `config_of`). `batched_gemm` and `combined` keep their own overloads.
- `ttm.h` shrank from 1471 to about 650 lines, `tensor_times_vector.h` from 1665 to about 710.
- Tests `EveryNumberOfFusedModes` run every valid r̂ with seven configurations over all layouts and modes. Tests `ChunksOfCases6And7` split cases 6 and 7 into 1, 2, 3 and nn chunks with four configurations.

Still open: `create_plan` and `execute` as public interface, the profiler on runtime configuration.

## Why

`include/tlib/detail/ttm.h` has 20 overloads of `ttm(parallel_policy, slicing_policy, fusion_policy, ...)`.
Each overload repeats four tasks:

1. It distinguishes the eight BLAS cases. `is_case<8>` appears 26 times.
2. It splits the iteration space into slices or subtensors.
3. It runs the calls sequentially, with `omp for`, with `taskloop` or with `task`. Six nearly equal recursions `*_over_gemm_with_*` do this.
4. It sets the BLAS threads and the nesting.

The ICCS 2027 paper needs three axes that this design cannot express without new overloads:

- the number of fused modes `r̂`, of which slices (`r̂ = 1`) and the largest subtensor (`r̂ = q̂−1`) are only the ends,
- the thread split `P_loop × P_blas = P`, which the profiler currently instantiates as a template parameter,
- the decomposition of cases 6 and 7 into several calls.

An ablation must switch each axis on its own. With tag overloads, the number of variants grows with the product of the axes.

## Prior art

Well-known libraries separate what to compute from how to run it.

| Library | Pattern | Source |
|---|---|---|
| HPTT | `auto plan = hptt::create_plan(perm, dim, alpha, A, size, ..., hptt::ESTIMATE, numThreads); plan->execute();` The plan picks loop order and thread distribution by a model (`ESTIMATE`) or by trying (`MEASURE`, `PATIENT`, `CRAZY`). | `/opt/hptt/include/hptt.h:79`, `hptt_types.h:22` in the tensor image |
| FFTW | `fftw_plan_dft(..., FFTW_MEASURE)`, then `fftw_execute`. HPTT follows this model. | |
| BLIS, AOCL | `bli_thread_set_ways(jc, pc, ic, jr, ir)` spreads P over the five gemm loops. `bli_thread_partition_2x2` splits threads between two loops by their work. | `blis.h:20716`, `:20779` |
| TBLIS | `tci::communicator::gang` splits a thread team recursively into subteams. | `tci/communicator.h:336` |
| cuTENSOR, oneDNN | descriptor, plan, then `contract` or `execute` with the data pointers | |
| Halide, TACO | an algorithm says what to compute, a schedule says how | |

Our `P_loop × P_blas` is the idea of BLIS one level higher: the loop over slices outside, the gemm loops inside.

## Overview

```
problem (dims, strides, layout, q)  ──┐
config  (r̂, P_loop, P_blas, schedule) ┴─► plan ──execute(a, b, c)──► executor ──► gemm, gemm, gemm, ...
```

- The plan is built once and does not change. It knows the shape of one gemm and the list of all gemm calls.
- The executor takes the list and distributes it over loop threads and BLAS threads.
- The data pointers arrive at `execute`, as in cuTENSOR. A plan therefore works for new data of the same shape. HOOI repeats the same TTM shapes in every iteration.

## Plan

The plan decides the BLAS case once and stores the result as L equal gemm calls.

```cpp
struct gemm_shape {                 // one gemm: C' = A' * B^T
    std::size_t m, n, k;            // rows, columns, contraction length
    std::size_t lda, ldb, ldc;
    bool col_major;
};

class plan {
public:
    plan(problem const&, config const&);
    gemm_shape  shape() const;                                          // equal for all calls
    std::size_t calls() const;                                          // L
    std::pair<std::size_t,std::size_t> offsets(std::size_t i) const;    // offsets of A' and C' in call i
    config const& settings() const;
private:
    gemm_shape shape_;
    std::vector<std::size_t> dims_, stride_a_, stride_c_;               // loop modes outside the gemm
    config config_;
};
```

| Case | gemm shape | L |
|---|---|---|
| 1 to 7 | one call over the whole tensor | 1, or `chunks` with the decomposition of cases 6 and 7 |
| 8, `r̂ = 1` (slice) | (n_{π₁} × n_q) · (n_q × m) | product of all other modes except π₁ and q |
| 8, any `r̂` | (n̂ × n_q) · (n_q × m) with n̂ = ∏_{r≤r̂} n_{π_r} and `lda` = w_q | product of the modes π_{r̂+1} ... π_{q̂−1} and π_{q̂+1} ... π_p |
| 8, `r̂ = q̂−1` | largest subtensor, the current subtensor variant | product of the modes π_{q̂+1} ... π_p |

The plan stores no list of offsets.
`offsets(i)` decomposes i into the indices of the loop modes and multiplies them by the strides.
This costs p divisions per call, while one gemm takes microseconds to milliseconds.
Memory stays small for large L, for example at high order with small modes.

L and `shape()` are the two quantities from which the selection rule of the paper derives the thread split.

## Executor

```cpp
enum class schedule { sequential, loop, taskloop, task };

class executor {
public:
    explicit executor(config const& c);
    template<class gemm_t, class value_t>
    void run(plan const& p, gemm_t&& gemm, const value_t* a, const value_t* b, value_t* c) const;
};
```

`run` chooses the path by the configuration:

```
L == 1 or P_loop == 1   →  BLAS threads = P_blas, calls one after another      (par-blas)
P_blas == 1             →  omp parallel for over i, single-threaded BLAS        (par-loop)
otherwise               →  nested_parallelism                                   (combination)
                           #pragma omp parallel num_threads(P_loop)
                           { inner_blas_threads{P_blas};      // once per thread, not per call
                             #pragma omp for schedule(static)
                             for i: gemm(a + off_a(i), b, c + off_c(i)) }
```

- `schedule::taskloop` and `schedule::task` run the same loop over tasks. The six recursions `*_over_gemm_with_*` disappear.
- The RAII helpers `nested_parallelism` and `inner_blas_threads` belong to the executor alone. No variant has to set them itself.
- The gemm arrives as a template parameter, not as `std::function`, so the compiler can inline it.

## Interface

```cpp
auto plan = tlib::ttm::create_plan(problem, config);   // empty fields: the selection rule decides (ESTIMATE)
plan.execute(a, b, c);                                  // any number of times, also with new data
```

- Empty fields in `config` let the selection rule decide, as `ESTIMATE` in HPTT.
- A later `MEASURE` tries the splits and keeps the best. It corresponds to the oracle of the paper.
- The tag interface stays as a thin wrapper. `ttm(parallel_loop_t, slice_t, all_t, ...)` becomes `create_plan(problem, {.fusion = 1, .loop_threads = cores, .blas_threads = 1}).execute(...)`.

ttv needs gemv instead of gemm. Plan and executor stay the same, only the shape describes a matrix-vector product.
A common core such as `tlib::detail::plan<kernel_shape>` pays off once ttm is stable.

## Instances

### Small example to check by hand

A has order 4 with `na = (4, 3, 5, 2)`, layout π = (1,2,3,4) and strides `wa = (1, 4, 12, 60)`.
The contraction runs in mode q = 3 with a matrix B of size m × n_q = 6 × 5. This is case 8 with q̂ = 3.
C has the modes `(4, 3, 6, 2)` and the strides `wc = (1, 4, 12, 72)`.

```cpp
auto const problem = tlib::ttm::problem{ .q = 3, .p = 4, .na = na, .wa = wa, .pia = pia, .m = 6 };

auto slices    = tlib::ttm::create_plan(problem, { .fusion = 1 });   // r̂ = 1
auto subtensor = tlib::ttm::create_plan(problem, { .fusion = 2 });   // r̂ = q̂−1 = 2
```

| | `slices` (r̂ = 1) | `subtensor` (r̂ = 2) |
|---|---|---|
| gemm | C' (4×6) = A' (4×5) · Bᵀ (5×6) | C' (12×6) = A' (12×5) · Bᵀ (5×6) |
| `lda`, `ldc` | 12, 12 | 12, 12 |
| loop modes | mode 2 (n = 3) and mode 4 (n = 2) | mode 4 (n = 2) |
| `calls()` = L | 3 · 2 = 6 | 2 |

Offsets of `slices` with i = i₂ + 3·i₄:

| i | i₂ | i₄ | offset A = 4·i₂ + 60·i₄ | offset C = 4·i₂ + 72·i₄ |
|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 |
| 1 | 1 | 0 | 4 | 4 |
| 2 | 2 | 0 | 8 | 8 |
| 3 | 0 | 1 | 60 | 72 |
| 4 | 1 | 1 | 64 | 76 |
| 5 | 2 | 1 | 68 | 80 |

`subtensor` has i = i₄, offset A = 60·i and offset C = 72·i for the calls 0 and 1.

The same plan `slices` with three executor configurations on P = 8 cores:

```
{P_loop=1, P_blas=8}  par-blas:     T0: 0 1 2 3 4 5                 8 BLAS threads per gemm
{P_loop=8, P_blas=1}  par-loop:     T0:0 T1:1 T2:2 T3:3 T4:4 T5:5   T6 and T7 idle
{P_loop=2, P_blas=4}  combination:  T0: 0 1 2   T1: 3 4 5           4 BLAS threads per gemm
```

par-loop leaves 2 of 8 cores idle because L = 6 < P. The split 2 × 4 uses all cores.

### Realistic example on 64 cores

A has `na = (128, 128, 64, 64)`, q = 3 and m = 64, a Tucker-like TTM with small rank.

| Plan | gemm (M × K · K × N) | FLOP per gemm | L | reasonable splits |
|---|---|---|---|---|
| r̂ = 1 | 128 × 64 · 64 × 64 | 1.0 M | 128 · 64 = 8192 | 64 × 1, the gemm is too small for several threads |
| r̂ = 2 | 16384 × 64 · 64 × 64 | 134 M | 64 | 64 × 1, 16 × 4 or 8 × 8, the measurement decides |

With equal total work, `r̂` moves the load from many small gemm calls to few large ones. The best split moves with it.

### Cases 1 to 7 and their decomposition

With q = 4 = π_p in the small example, one gemm covers the whole tensor.

```cpp
auto one   = tlib::ttm::create_plan(problem_q4, {});               // L = 1
auto split = tlib::ttm::create_plan(problem_q4, { .chunks = 4 });  // L = 4, the long mode in 4 pieces
```

`split` turns one large gemm into four smaller ones, which the executor distributes like the calls of case 8.

## Tests

1. Plan: `shape()` and `calls()` match for every case and every valid `r̂`. The work of all calls adds up to the whole TTM.
2. Executor: every split gives the sequential result. Inside the loop, `get_blas_threads() == P_blas` holds.
3. Whole: the existing tests run through the old wrappers. A new test covers the grid of `r̂`, splits and schedules.
4. Experiments: `variant-threads` and `nested-binding` in the repository iccs27-experiments show that the new paths use at most P threads and stay in their blocks. Until 2026-11-16 they lay in `test/experiments`, tag `iccs27-import`.

## Open questions

- Do the data pointers belong into the plan (HPTT, FFTW) or into `execute` (cuTENSOR)? The draft takes `execute` for the reuse in HOOI.
- How strict is the check at construction? The draft rejects `P_loop × P_blas > P` and `r̂` outside 1 ... q̂−1 with an exception instead of correcting them silently.
- How does a measured plan persist? FFTW calls this wisdom. The paper does not need it.

## Order of work

1. Build `plan` with `r̂`. The sequential execution must match the current result for every `r̂`.
2. Build `executor` with `loop`, `taskloop`, `task` and the split `P_loop × P_blas`.
3. Turn the 20 old overloads into wrappers and delete the old recursions.
4. Switch the profiler to runtime configuration.
5. Repeat for ttv, possibly with a common core.
