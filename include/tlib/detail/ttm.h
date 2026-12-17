/*
 *   Copyright (C) 2024 Cem Bassoy (cem.bassoy@gmail.com)
 *
 *   This program is free software: you can redistribute it and/or modify
 *   it under the terms of the GNU Lesser General Public License as published by
 *   the Free Software Foundation, either version 3 of the License, or
 *   (at your option) any later version.
 *
 *   This program is distributed in the hope that it will be useful,
 *   but WITHOUT ANY WARRANTY; without even the implied warranty of
 *   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *   GNU General Public License for more details.
 *
 *   You should have received a copy of the GNU General Public License
 *   along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/



#pragma once

#include <cstddef>
#include <stdexcept>
#include <cassert>
#include <numeric>
#include <algorithm>
#include <thread>
#include <functional>
#include <utility>

#include "mtm.h"
#include "tags.h"
#include "cases.h"
#include "strides.h"
#include "index.h"


// omp.h comes first: blis.h of AOCL includes it inside extern "C", which GCC 15 rejects
#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef USE_OPENBLAS
#include <cblas.h>
#endif

#ifdef USE_MKL
#include <mkl.h>
#include <mkl_cblas.h>
#endif

#ifdef USE_BLIS
#include <blis.h>
#include <cblas.h>
#endif

#include <cstdlib>
#include <fstream>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

#ifdef __linux__
#include <sched.h>
#endif

namespace tlib::ttm::detail{

/* @brief Returns the number of physical cores that the process may use
 *
 * With OMP_PROC_BIND the OpenMP runtime binds the main thread to its place, libgomp even before main.
 * The mask of the main thread then shows one place only, so the CPUs come from all places if there are any.
*/
static inline unsigned get_number_cores()
{
    auto cpus = std::set<int>{};
#ifdef _OPENMP
    for(int p = 0; p < omp_get_num_places(); ++p){
        auto ids = std::vector<int>(std::size_t(omp_get_place_num_procs(p)));
        omp_get_place_proc_ids(p, ids.data());
        cpus.insert(ids.begin(), ids.end());
    }
#endif
#ifdef __linux__
    auto mask = cpu_set_t{};
    CPU_ZERO(&mask);
    if(cpus.empty() && sched_getaffinity(0, sizeof(mask), &mask) == 0)
        for(int i = 0; i < CPU_SETSIZE; ++i)
            if(CPU_ISSET(i, &mask))
                cpus.insert(i);
#endif

    auto cores = std::set<std::pair<int,int>>{};
    for(auto i : cpus){
        auto const dir = "/sys/devices/system/cpu/cpu" + std::to_string(i) + "/topology/";
        auto package = std::ifstream(dir + "physical_package_id");
        auto core    = std::ifstream(dir + "core_id");
        int p = 0, c = 0;
        if(package >> p && core >> c)
            cores.insert({p, c});
    }

    if(!cores.empty())
        return unsigned(cores.size());
    if(!cpus.empty())
        return unsigned(cpus.size());
    return std::max(1u, std::thread::hardware_concurrency());
}



// inline: one object in the program, not one per translation unit
inline const unsigned cores = get_number_cores();


template<class size_t>
inline void set_blas_threads(size_t num)
{
#ifdef USE_OPENBLAS
    // OpenBLAS built with OpenMP (openblas_get_parallel() == 2) takes its threads from the OpenMP threads of the
    // calling thread and overrides openblas_set_num_threads with them, so both are set.
    openblas_set_num_threads(num);
#ifdef _OPENMP
    if(openblas_get_parallel() == 2)
        omp_set_num_threads(int(num));
#endif
#elif defined USE_MKL
    mkl_set_num_threads(num);
#elif defined USE_BLIS
    bli_thread_set_num_threads(num);
#endif
}

static inline int get_blas_threads()
{
#ifdef USE_OPENBLAS
#ifdef _OPENMP
    if(openblas_get_parallel() == 2)
        return omp_get_max_threads();
#endif
    return openblas_get_num_threads();
#elif defined USE_MKL
    return mkl_get_max_threads();
#elif defined USE_BLIS
    return bli_thread_get_num_threads();
#endif
}



inline void set_blas_threads_max()
{
    set_blas_threads(cores);
}

inline void set_blas_threads_min()
{
    set_blas_threads(1);
}


/* @brief Sets the BLAS threads of a loop thread, MKL and BLIS restore the previous thread-local value at destruction
 *
 * OpenBLAS with pthreads keeps one global value, which every variant sets again before its first call. OpenBLAS
 * with OpenMP keeps it in the OpenMP threads of the loop thread, which end with the parallel region.
*/
class inner_blas_threads
{
public:
    explicit inner_blas_threads(unsigned num)
    {
#ifdef USE_MKL
        previous_ = mkl_set_num_threads_local(int(num));
#elif defined USE_BLIS
        previous_ = get_blas_threads();
        set_blas_threads(num);
#else
        set_blas_threads(num);
#endif
    }

    ~inner_blas_threads()
    {
#ifdef USE_MKL
        mkl_set_num_threads_local(previous_);
#elif defined USE_BLIS
        if(previous_ > 0)
            set_blas_threads(previous_);
#endif
    }

    inner_blas_threads(inner_blas_threads const&) = delete;
    inner_blas_threads& operator=(inner_blas_threads const&) = delete;

private:
    [[maybe_unused]] int previous_ = 0;
};

struct thread_split { unsigned loop_threads; unsigned blas_threads; };

/* @brief Splits the cores into loop threads and BLAS threads whose product does not exceed the cores
 *
 * \param loop_threads number of loop threads, 0 picks min(iterations, cores)
 * \param iterations number of independent loop iterations
*/
inline thread_split split_threads(unsigned loop_threads, std::size_t iterations)
{
    if(loop_threads == 0u)
        loop_threads = unsigned(std::min<std::size_t>(iterations, cores));
    loop_threads = std::clamp(loop_threads, 1u, cores);
    return {loop_threads, std::max(1u, cores/loop_threads)};
}

/* @brief Limits the active levels to the active level of the caller plus levels until destruction
 *
 * A ttm call sets the limit once, outside of every parallel region it opens, because omp_set_max_active_levels is only
 * specified there. levels counts the teams below the caller: 1 for the BLAS team of a sequential or single call,
 * 2 for a loop team and the BLAS teams below it, and one more for the team of a compact placement.
 * The limit stays unchanged if the caller runs inside a parallel region, then the caller owns it.
 * static_mkl disables the dynamic threads of MKL, so a loop thread gets the BLAS threads that it asks for.
*/
class nested_parallelism
{
public:
    explicit nested_parallelism(int levels = 2, bool static_mkl = true)
    {
#ifdef _OPENMP
        if(!in_parallel()){
            levels_ = omp_get_max_active_levels();
            omp_set_max_active_levels(omp_get_active_level() + levels);
            set_    = true;
        }
#endif
#ifdef USE_MKL
        if(static_mkl){
            dynamic_ = mkl_get_dynamic();
            mkl_set_dynamic(0);
            mkl_    = true;
        }
#endif
        (void)levels; (void)static_mkl;
    }

    ~nested_parallelism()
    {
#ifdef _OPENMP
        if(set_)
            omp_set_max_active_levels(levels_);
#endif
#ifdef USE_MKL
        if(mkl_)
            mkl_set_dynamic(dynamic_);
#endif
    }

    nested_parallelism(nested_parallelism const&) = delete;
    nested_parallelism& operator=(nested_parallelism const&) = delete;

private:
    [[maybe_unused]] int  levels_  = 1;
    [[maybe_unused]] int  dynamic_ = 1;
    [[maybe_unused]] bool set_     = false;
    [[maybe_unused]] bool mkl_     = false;
};


/* @brief Computes number of elements between modes start and finish
 *
 *
 * nn = n_{\pi_{start}} * n_{\pi_{start+1}} * ... * n_{\pi_{finish}}
 *
 * \param n dimension tuple
 * \param pi layout tuple
 * \param start starting mode (one-based)
 * \param finish end mode (one-based)
*/

template<class size_t>
inline auto product(size_t const*const n, size_t const*const pi, unsigned start, unsigned finish)
{

    size_t nn = 1;
    for(unsigned r = start-1; r<(finish-1); ++r){
        nn *= n[pi[r]-1];
    }

    return nn;
}





/* @brief How the loop over the gemm calls runs */
enum class schedule { sequential, loop, taskloop, task };

/* @brief Where T = loop_threads * blas_threads < cores threads run
 *
 * spread  over all cores, so T threads may use several sockets and all their caches
 * compact on the first cores of the places, so T threads up to the cores of one socket stay on it
*/
enum class placement { spread, compact };

/* @brief Thread split, schedule and placement of a parallel ttm
 *
 * loop_threads * blas_threads must not exceed the cores.
 * collapse = false parallelizes only the outer modes after q, the inner modes run inside each iteration.
*/
struct config
{
    unsigned  loop_threads = 1u;
    unsigned  blas_threads = 1u;
    schedule  sched        = schedule::sequential;
    bool      collapse     = true;
    placement place        = placement::spread;
};


/* @brief Decides the BLAS case once and describes the work as outer * inner gemm calls
 *
 * Cases 1 to 7 need one BLAS call over the whole tensor.
 * Cases 6 and 7 can split it into chunks calls over the nn = n_1 * ... * n_p / n_q columns (q = pi_1) or rows (q = pi_p).
 * Chunk i covers [i*nn/chunks, (i+1)*nn/chunks), so the chunks differ by at most one column or row.
 * In case 8 the first fused_modes modes of the layout form the rows of a gemm operand.
 * 1 gives slices, qh-1 with qh = pi^{-1}(q) the largest subtensors, and 0 stands for qh-1.
 * The remaining modes form two contiguous blocks, inner between the fused modes and q and outer after q.
 * Call i therefore starts at a + (i / inner) * outer stride + (i % inner) * inner stride.
 *
 * A and C may be subtensors whose modes are contiguous but cut: stride 1 in the first mode of the layout and
 * w_{pi_{r+1}} >= w_{pi_r} n_{pi_r}. Then every case runs like case 8: the modes with w_{pi_{r+1}} = w_{pi_r} n_{pi_r}
 * fuse into the rows (columns for q = pi_1) of the gemm, the BLAS leading dimension is the first stride with a gap,
 * and a loop runs over all other modes. This plan has no chunks.
 * Every dimension and leading dimension that goes to the BLAS must fit into an int, a plan throws otherwise.
 * Only case 6 splits itself into chunks to stay below the limit.
*/
class plan
{
public:
    static constexpr unsigned slices = 1u, subtensors = 0u;

    template<class size_t>
    plan(unsigned fused_modes, unsigned q, unsigned p,
         size_t const*const na, size_t const*const wa, size_t const*const pia,
         size_t const*const nb, size_t const*const pib,
         size_t const*const nc, size_t const*const wc, unsigned chunks = 1u)
        : q_(q), p_(p)
        , na_(na,na+p), pia_(pia,pia+p), nb_(nb,nb+2), nc_(nc,nc+p)
        , is_cm_(pib[0] == 1)
    {
        m_  = nc[q-1];
        nq_ = na[q-1];

        if(!is_dense_strides(pia, na, wa, p) || !is_dense_strides(pia, nc, wc, p)){
            if(chunks != 1u)
                throw std::runtime_error("Error in tlib::ttm: chunks are not available for subtensors with gaps between their modes.");
            plan_cut(fused_modes, q, p, na, wa, pia, nc, wc);
            return;
        }

        auto const case67 = is_case<6>(p,q,pia) || is_case<7>(p,q,pia);
        if(chunks == 0u || (chunks > 1u && !case67))
            throw std::runtime_error("Error in tlib::ttm: chunks must be at least 1 and may exceed 1 only in cases 6 and 7.");

        auto const nn = std::accumulate(na, na+p, std::size_t{1}, std::multiplies<>()) / nq_;
        auto const limit = std::size_t(std::numeric_limits<int>::max());

        // the gemm over nn columns of case 6 splits itself if nn exceeds the int range
        if(case67 && chunks == 1u && nn > limit && is_case<6>(p,q,pia))
            chunks = unsigned(nn / limit + 1u);

        if(case67 && chunks > 1u){
            nn_ = nn;
            if(chunks > nn_)
                throw std::runtime_error("Error in tlib::ttm: more chunks than columns or rows to split.");
            check_blas_int({m_, nq_, (nn_ + chunks - 1u) / chunks, is_case<7>(p,q,pia) ? nn_ : nq_});
            single_ = false;
            first_  = is_case<6>(p,q,pia);
            chunks_ = chunks;
            outer_  = chunks;
            return;
        }

        if(!is_case<8>(p,q,pia)){
            check_blas_int({na[0], p > 1u ? std::size_t(na[1]) : std::size_t(1), nq_, m_, nn});
            return;
        }

        single_ = false;
        auto const qh = inverse_mode(pia, pia+p, q);

        auto const r = fused_modes == 0u ? qh-1 : fused_modes;
        if(r >= qh)
            throw std::runtime_error("Error in tlib::ttm: the number of fused modes must lie between 1 and pi^{-1}(q)-1.");

        rows_  = product(na, pia, 1, r+1);
        lda_   = wa[q-1];
        ldc_   = wc[q-1];

        inner_ = product(na, pia, r+1, qh);
        wai_   = wa[pia[r]-1];
        wci_   = wc[pia[r]-1];

        outer_ = product(na, pia, qh+1, p+1);
        wao_   = wa[pia[qh]-1];
        wco_   = wc[pia[qh]-1];
        check_blas_int({rows_, m_, nq_, lda_, ldc_});
    }

    std::size_t rows()   const { return rows_; }

    bool        single() const { return single_; }
    std::size_t outer()  const { return outer_; }
    std::size_t inner()  const { return inner_; }
    std::size_t calls()  const { return outer_*inner_; }

    /* @brief Runs the one BLAS call of cases 1 to 7 */
    template<class value_t>
    void run_single(const value_t *a, const value_t *b, value_t *c) const
    {
        if(cut_)         run_call(0u, a, b, c);
        else if(is_cm_)  mtm_cm(q_, p_, a, na_.data(), pia_.data(), b, nb_.data(), c, nc_.data());
        else             mtm_rm(q_, p_, a, na_.data(), pia_.data(), b, nb_.data(), c, nc_.data());
    }

    /* @brief Runs gemm call i of case 8, of a subtensor with gaps, or chunk i of cases 6 and 7 */
    template<class value_t>
    void run_call(std::size_t i, const value_t *a, const value_t *b, value_t *c) const
    {
        if(cut_){
            auto oa = std::size_t{0}, oc = std::size_t{0};
            for(auto const& d : loops_){
                auto const k = i % d.n;
                i /= d.n;
                oa += k*d.wa;
                oc += k*d.wc;
            }
            auto const aa = a + oa;
            auto const cc = c + oc;
            if(rows_form_){
                if(is_cm_) gemm_col_tr2::run<value_t>(aa, b, cc,   rows_, m_, nq_,   lda_, m_, ldc_);
                else       gemm_row    ::run<value_t>(b, aa, cc,   m_, rows_, nq_,   nq_, lda_, ldc_);
            }
            else{
                if(is_cm_) gemm_col    ::run<value_t>(b, aa, cc,   m_, rows_, nq_,   m_, lda_, ldc_);
                else       gemm_row_tr2::run<value_t>(aa, b, cc,   rows_, m_, nq_,   lda_, nq_, ldc_);
            }
            return;
        }
        if(chunks_ > 1u){
            auto const j = i*nn_/chunks_, n = (i+1)*nn_/chunks_ - j;
            if(first_ && is_cm_)  gemm_col    ::run<value_t>(b, a+j*nq_, c+j*m_,   m_, n, nq_,   m_, nq_, m_);   // C(m,n) = B(m,nq) A(nq,n)
            else if(first_)       gemm_row_tr2::run<value_t>(a+j*nq_, b, c+j*m_,   n, m_, nq_,   nq_, nq_, m_);  // C(n,m) = A(n,nq) B(m,nq)'
            else if(is_cm_)       gemm_col_tr2::run<value_t>(a+j, b, c+j,          n, m_, nq_,   nn_, m_, nn_);  // C(n,m) = A(n,nq) B(m,nq)'
            else                  gemm_row    ::run<value_t>(b, a+j, c+j,          m_, n, nq_,   nq_, nn_, nn_); // C(m,n) = B(m,nq) A(nq,n)
            return;
        }
        auto const k = i / inner_, j = i % inner_;
        auto const aa = a + k*wao_ + j*wai_;
        auto const cc = c + k*wco_ + j*wci_;
        if(is_cm_) gemm_col_tr2::run<value_t>(aa, b, cc,   rows_, m_, nq_,   lda_, m_, ldc_);
        else       gemm_row    ::run<value_t>(b, aa, cc,   m_, rows_, nq_,   nq_, lda_, ldc_);
    }

private:
    struct loop_dim { std::size_t n, wa, wc; };

    /* Plans a subtensor with gaps between its modes, see the class description
     *
     * rows_form_: modes before q fuse into the rows of an (rows x nq) operand, the other modes loop.
     * Otherwise q = pi_1 and the modes after q fuse into the columns of an (nq x cols) operand, held in rows_.
    */
    template<class size_t>
    void plan_cut(unsigned fused_modes, unsigned q, unsigned p,
                  size_t const*const na, size_t const*const wa, size_t const*const pia,
                  size_t const*const nc, size_t const*const wc)
    {
        cut_ = true;
        auto const qh = inverse_mode(pia, pia+p, q);   // one-based position of q in the layout
        auto const mode = [&](unsigned pos){ return std::size_t(pia[pos]-1u); };   // zero-based pos
        // modes at positions pos and pos+1 are adjacent in the memory of A and of C
        auto const fusable = [&](unsigned pos){
            auto const k = mode(pos), l = mode(pos+1);
            return wa[l] == wa[k]*na[k] && wc[l] == wc[k]*nc[k];
        };
        auto const add_loop = [&](unsigned pos){ loops_.push_back({std::size_t(na[mode(pos)]), std::size_t(wa[mode(pos)]), std::size_t(wc[mode(pos)])}); };

        rows_form_ = qh > 1u;
        rows_ = 1u;
        unsigned first_loop = 0u;
        if(rows_form_){
            // positions 0..qh-2 lie before q
            auto fused = 1u;
            while(fused < qh-1u && fusable(fused-1u))
                ++fused;
            if(fused_modes != 0u){
                if(fused_modes >= qh)
                    throw std::runtime_error("Error in tlib::ttm: the number of fused modes must lie between 1 and pi^{-1}(q)-1.");
                fused = std::min(fused, fused_modes);
            }
            for(unsigned pos = 0u; pos < fused; ++pos)
                rows_ *= na[mode(pos)];
            lda_ = wa[q-1];
            ldc_ = wc[q-1];
            for(unsigned pos = fused; pos+1u < qh; ++pos)
                add_loop(pos);
            inner_ = 1u;
            for(auto const& d : loops_)
                inner_ *= d.n;
            first_loop = qh;   // positions after q
        }
        else if(p == 1u){
            rows_ = 1u;
            lda_  = nq_;
            ldc_  = m_;
        }
        else{
            // positions 1..p-1 lie after q = pi_1
            auto fused = 1u;
            while(fused+1u < p && fusable(fused))
                ++fused;
            for(unsigned pos = 1u; pos <= fused; ++pos)
                rows_ *= na[mode(pos)];
            lda_ = wa[mode(1u)];
            ldc_ = wc[mode(1u)];
            first_loop = fused+1u;
        }
        for(unsigned pos = first_loop; pos < p; ++pos)
            add_loop(pos);
        outer_ = 1u;
        for(auto const& d : loops_)
            outer_ *= d.n;
        outer_ /= inner_;
        single_ = calls() == 1u;
        check_blas_int({rows_, m_, nq_, lda_, ldc_});
    }

    unsigned q_, p_;
    std::vector<std::size_t> na_, pia_, nb_, nc_;
    bool is_cm_;
    bool single_ = true;
    bool cut_ = false, rows_form_ = true;
    std::vector<loop_dim> loops_;       // subtensor with gaps, from the innermost loop to the outermost
    std::size_t rows_ = 0, m_ = 0, nq_ = 0, lda_ = 0, ldc_ = 0;
    std::size_t nn_ = 0, chunks_ = 1;   // cases 6 and 7
    bool first_ = false;                // q = pi_1 (case 6), otherwise q = pi_p (case 7)
    std::size_t outer_ = 1, inner_ = 1;
    std::size_t wao_ = 0, wco_ = 0, wai_ = 0, wci_ = 0;
};


/* @brief Runs a plan with the threads and the schedule of a configuration, placed as spread */
template<class value_t>
inline void execute_spread(plan const& pl, config const& cf, const value_t *a, const value_t *b, value_t *c)
{
    if(pl.single()){
        set_blas_threads(cf.loop_threads * cf.blas_threads);
        pl.run_single(a, b, c);
        return;
    }

    auto const calls = pl.calls();

    if(cf.sched == schedule::sequential || cf.loop_threads == 1u){
        set_blas_threads(cf.blas_threads);
        assert(get_blas_threads() == int(cf.blas_threads));
        for(std::size_t i = 0u; i < calls; ++i)
            pl.run_call(i, a, b, c);
        return;
    }

    #pragma omp parallel num_threads(cf.loop_threads) proc_bind(spread)
    {
        auto const inner_blas = inner_blas_threads{cf.blas_threads};
        assert(get_blas_threads() == int(cf.blas_threads));

        if(cf.sched == schedule::loop && cf.collapse){
            #pragma omp for schedule(static)
            for(std::size_t i = 0u; i < calls; ++i)
                pl.run_call(i, a, b, c);
        }
        else if(cf.sched == schedule::loop){
            #pragma omp for schedule(static)
            for(std::size_t k = 0u; k < pl.outer(); ++k)
                for(std::size_t j = 0u; j < pl.inner(); ++j)
                    pl.run_call(k*pl.inner()+j, a, b, c);
        }
        else if(cf.sched == schedule::taskloop){
            #pragma omp single
            {
                #pragma omp taskloop untied
                for(std::size_t i = 0u; i < calls; ++i)
                    pl.run_call(i, a, b, c);
            }
        }
        else{
            #pragma omp single
            for(std::size_t i = 0u; i < calls; ++i){
                #pragma omp task untied firstprivate(i)
                pl.run_call(i, a, b, c);
            }
        }
    }
}



/* @brief Runs a plan with the threads, the schedule and the placement of a configuration
 *
 * compact opens a team of cores/T threads with proc_bind(spread), which gives every member a block of
 * at least T neighbouring places. Only thread 0 works, so the plan runs inside the first block.
 * The other members wait at the barrier: letting them sleep would cost a wake-up of about 5 us per call.
 * One thread runs on the first place either way.
 * The limit of the active levels is set here, before the first parallel region, and not inside a region.
*/
template<class value_t>
inline void execute(plan const& pl, config const& cf, const value_t *a, const value_t *b, value_t *c)
{
    auto const threads = cf.loop_threads * cf.blas_threads;
    if(threads > cores)
        throw std::runtime_error("Error in tlib::ttm: loop threads times BLAS threads exceed the cores.");

    auto const loops = !pl.single() && cf.sched != schedule::sequential && cf.loop_threads > 1u;

    if(cf.place == placement::spread || threads == cores || threads == 1u){
        // one team below the caller for the BLAS, two if a loop team opens first
        auto const nested = nested_parallelism{loops ? 2 : 1, loops};
        execute_spread(pl, cf, a, b, c);
        return;
    }

    // the limit counts the compact team, the loop team and one BLAS team below it
    auto const nested = nested_parallelism{loops ? 3 : 2, true};
    #pragma omp parallel num_threads(cores/threads) proc_bind(spread)
#ifdef _OPENMP
    if(omp_get_thread_num() == 0)
#endif
        execute_spread(pl, cf, a, b, c);
}

/* @brief Maps the tags of the old interface to a number of fused modes and a configuration */
template<class slicing_t>
constexpr unsigned fused_modes_of(slicing_t)
{
    return std::is_same_v<slicing_t, slicing_policy::subtensor_t> ? plan::subtensors : plan::slices;
}

template<class parallel_t, class fusion_t>
inline config config_of(parallel_t, fusion_t, plan const& pl, unsigned loop_threads = 0u)
{
    namespace pp = parallel_policy;
    if constexpr (std::is_same_v<parallel_t, pp::sequential_t>)
        return {1u, 1u, schedule::sequential};
    else if constexpr (std::is_same_v<parallel_t, pp::parallel_blas_t>)
        return {1u, cores, schedule::sequential};
    else if constexpr (std::is_same_v<parallel_t, pp::parallel_loop_t>)
        return {cores, 1u, schedule::loop, !std::is_same_v<fusion_t, fusion_policy::outer_t>};
    else if constexpr (std::is_same_v<parallel_t, pp::parallel_taskloop_t>)
        return {cores, 1u, schedule::taskloop};
    else if constexpr (std::is_same_v<parallel_t, pp::parallel_task_t>)
        return {cores, 1u, schedule::task};
    else{
        static_assert(std::is_same_v<parallel_t, pp::parallel_loop_blas_t>, "This type of ttm is not defined.");
        if(pl.single())
            return {1u, cores, schedule::sequential};
        auto const split = split_threads(loop_threads, pl.calls());
        return {split.loop_threads, split.blas_threads, schedule::loop};
    }
}


/**
 * \brief Implements a tensor-times-matrix multiplication
 *
 * @tparam value_t          type of the elements, usually float or double
 * @tparam size_t           type of the extents, strides and layout elements, usually std::size_t
 * @tparam parallel_policy  type of the parallelization method, e.g. sequential, parallel_blas, parallel_loop
 * @tparam slicing_policy   type of the slicing method, e.g. slice or subtensor
 * @tparam fusion_policy    type of the loop fusion, outer parallelizes only the modes after q
*/
template<class value_t, class size_t, class parallel_t, class slicing_t, class fusion_t>
inline void ttm(
    parallel_t pp, slicing_t sp, fusion_t fp,
    unsigned const q, unsigned const p,
    const value_t *a, size_t const*const na, size_t const*const wa, size_t const*const pia,
    const value_t *b, size_t const*const nb, size_t const*const pib,
          value_t *c, size_t const*const nc, size_t const*const wc )
{
    auto const pl = plan(fused_modes_of(sp), q, p, na, wa, pia, nb, pib, nc, wc);
    execute(pl, config_of(pp, fp, pl), a, b, c);
}

/* @brief Parallel loop with multithreaded gemm, loop_threads = 0 gives the loop as many threads as it has iterations */
template<class value_t, class size_t, class slicing_t, class fusion_t>
inline void ttm(
    parallel_policy::parallel_loop_blas_t pp, slicing_t sp, fusion_t fp,
    unsigned const q, unsigned const p, unsigned const loop_threads,
    const value_t *a, size_t const*const na, size_t const*const wa, size_t const*const pia,
    const value_t *b, size_t const*const nb, size_t const*const pib,
          value_t *c, size_t const*const nc, size_t const*const wc )
{
    auto const pl = plan(fused_modes_of(sp), q, p, na, wa, pia, nb, pib, nc, wc);
    execute(pl, config_of(pp, fp, pl, loop_threads), a, b, c);
}



template<class value_t, class size_t>
inline void ttm(
        parallel_policy::batched_gemm_t, slicing_policy::subtensor_t, fusion_policy::all_t,
        unsigned const q, unsigned const p,
        const value_t *a, size_t const*const na, size_t const*const wa, size_t const*const pia,
        const value_t *b, size_t const*const nb, size_t const*const pib,
        value_t *c, size_t const*const nc, size_t const*const wc
        )
{
    // batched_gemm takes dense tensors: its batch strides and leading dimensions assume w_{pi_{r+1}} = w_{pi_r} n_{pi_r}
    if(!is_dense_strides(pia, na, wa, p) || !is_dense_strides(pia, nc, wc, p))
        throw std::runtime_error("Error in tlib::ttm: batched_gemm needs dense tensors, not subtensors with gaps between their modes.");

    auto is_cm = pib[0] == 1;

    set_blas_threads_max();
    assert(get_blas_threads() > 1 || get_blas_threads() <= int(cores));
    
    if(!is_case<8>(p,q,pia)){
        if(is_cm)
            mtm_cm(q, p,  a, na, pia, b, nb, c, nc );
        else
            mtm_rm(q, p,  a, na, pia, b, nb, c, nc );
    }
    else {
        assert(is_case<8>(p,q,pia));
        assert(q>0);
        assert(p>2);
#ifdef USE_MKL
        auto const qh = inverse_mode(pia, pia+p, q);

        // num = n[pi[qh+1]] * n[pi[qh+2]] * ... * n[pi[p]]
        auto pp = product(na, pia, qh+1,p+1);

        // w[pi[q]]  = 1 * n[pi[1]] * n[pi[2]] * ... * n[pi[qh-1]]
        auto const waq = wa[pia[qh]-1];
        auto const wcq = wc[pia[qh]-1];

        // num = n[pi[1]] * n[pi[2]] * ... * n[pi[qh-1]] with pi[qh] = q
        auto const nnq = product(na, pia, 1, qh);

        auto m      = nc[q-1];
        auto nq     = na[q-1];


        using index_t = MKL_INT;
        using vector  = std::vector<value_t>;
        using ivector = std::vector<index_t>;
        using vvector = std::vector<value_t*>;

        const auto L =  is_cm ? CblasColMajor : CblasRowMajor;
        const auto Ta = std::vector<CBLAS_TRANSPOSE>(pp,CblasNoTrans);
        const auto Tb = std::vector<CBLAS_TRANSPOSE>(pp,is_cm ? CblasTrans : CblasNoTrans);

        auto Ma = ivector(pp, is_cm ? nnq :   m);
        auto Na = ivector(pp, is_cm ?   m : nnq);
        auto Ka = ivector(pp, nq);

        auto ALPHAa = vector(pp,1.0);
        auto BETAa  = vector(pp,0.0);

        auto LDAa = ivector(pp, is_cm ? nnq :  nq);
        auto LDBa = ivector(pp, is_cm ?   m : nnq);
        auto LDCa = ivector(pp, is_cm ? nnq : nnq);

        auto Ba = vvector(pp,nullptr);
        auto Aa = vvector(pp,nullptr); // (value_t*)b
        auto Ca = vvector(pp,nullptr);

        for(size_t k = 0u; k < pp; ++k){
            Aa[k] = is_cm ? (value_t*)a+k*waq : (value_t*)b;
            Ba[k] = is_cm ? (value_t*)b       : (value_t*)a+k*waq;
            Ca[k] = c+k*wcq;
        }

        const auto gcount = index_t(pp);
        const auto gsize  = ivector(pp,1);
        auto const levels = blas_levels{};

        if constexpr (std::is_same_v<value_t,double>){
            cblas_dgemm_batch (L,Ta.data(),Tb.data(), Ma.data(),Na.data(),Ka.data(), ALPHAa.data(), (const value_t**)Aa.data(),LDAa.data(), (const value_t**)Ba.data(),LDBa.data(), BETAa.data(), Ca.data(),LDCa.data(), gcount, gsize.data());
        }
        else{
            cblas_sgemm_batch (L,Ta.data(),Tb.data(), Ma.data(),Na.data(),Ka.data(), ALPHAa.data(), (const value_t**)Aa.data(),LDAa.data(), (const value_t**)Ba.data(),LDBa.data(), BETAa.data(), Ca.data(),LDCa.data(), gcount, gsize.data());
        }
#else
        // case 8 has no batched call without MKL: fail instead of leaving C untouched
        throw std::runtime_error("Error in tlib::ttm: batched_gemm for case 8 needs MKL (cblas_dgemm_batch), build with USE_MKL.");
#endif
    }
}




template<class value_t, class size_t>
inline void ttm(
        parallel_policy::combined_t, slicing_policy::combined_t, fusion_policy::all_t,
        unsigned const q, unsigned const p,
        const value_t *a, size_t const*const na, size_t const*const wa, size_t const*const pia,
        const value_t *b, size_t const*const nb, size_t const*const pib,
        value_t *c, size_t const*const nc, size_t const*const wc
        )
{
    // subtensors with gaps between their modes run through the plan, which loops over the gaps
    if(!is_dense_strides(pia, na, wa, p) || !is_dense_strides(pia, nc, wc, p)){
        ttm(parallel_policy::parallel_loop_blas, slicing_policy::subtensor, fusion_policy::all,
            q, p,
            a, na, wa, pia,
            b, nb,     pib,
            c, nc, wc );
        return;
    }

    if(!is_case<8>(p,q,pia)){
        auto is_cm = pib[0] == 1;
        set_blas_threads_max();
        if(is_cm)
            mtm_cm(q, p,  a, na, pia, b, nb, c, nc );
        else
            mtm_rm(q, p,  a, na, pia, b, nb, c, nc );
            
        return;
    }
    

//=> compute `par-loop-count` with `par-loop` with `qD` slices
//=> IF `par-loop-count` > `num-procs` THEN use `par-loop` with `qD` slices.
//=> ELSE compute `par-loop-count` with `par-loop` with `2D` slices 
//    => IF `par-loop-count` > `num-procs` THEN use `par-loop` with `2D` slices
//    => ELSE use `par-gemm` with `qD` slices (`par-gemm` with `2D` slices does perform for non-symmetric and symmetric tensor shapes)
  
    
    
    assert(is_case<8>(p,q,pia));
    assert(q>0);
    assert(p>2);
    
    auto const qh = inverse_mode(pia, pia+p, q);

    // inner = n[pi[2]] * ... * n[pi[qh-1]] with pi[qh] = q
    auto const inner = product(na, pia, 2, qh);    
      
    // outer = n[pi[qh+1]] * n[pi[qh+2]] * ... * n[pi[p]]
    auto const outer = product(na, pia, qh+1,p+1);
        
    if( outer >= cores){
        ttm(parallel_policy::parallel_loop, slicing_policy::subtensor, fusion_policy::all,
            q, p,
            a, na, wa, pia,
            b, nb,     pib,
            c, nc, wc );
    }
    else {
      if(inner*outer >= cores) {
          ttm(parallel_policy::parallel_loop, slicing_policy::slice, fusion_policy::all,
              q, p,
              a, na, wa, pia,
              b, nb,     pib,
              c, nc, wc );        
      }
      else{
          ttm(parallel_policy::parallel_blas, slicing_policy::subtensor, fusion_policy::none,
              q, p,
              a, na, wa, pia,
              b, nb,     pib,
              c, nc, wc );
      }
    }
}


} // namespace tlib::ttm::detail
