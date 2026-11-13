// Experiment: do splits P_loop x P_blas inside the corners beat par-loop (P x 1) and par-blas (1 x P)?
// Runs ttm through plan and execute on SDRBench, TuckerMPI and synthetic shapes, every mode q,
// two ranks m, every valid number of fused modes in case 8, chunks = P_loop in cases 6 and 7,
// and every power-of-two split of the cores. Prints one CSV line per configuration.
// Usage: splits count|run [reps] [shape filter], OMP_PLACES and OMP_PROC_BIND come from the caller.
//   count  prints the number of measurements and the total work without running them
#include <tlib/ttm.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

using namespace tlib::ttm;
using st = std::size_t;

struct shape { const char* name; std::vector<st> n; };

// Near the original sizes, each tensor below about 3 GB in double.
static const std::vector<shape> shapes = {
    {"cesm",        {26, 1800, 3600}},
    {"hurricane",   {100, 500, 500, 13}},
    {"nyx/2",       {256, 512, 512, 6}},
    {"qmcpack",     {69, 69, 115, 288}},
    {"miranda",     {256, 384, 384, 7}},
    {"jicf",        {1500, 130, 43, 18}},
    {"s3d-tucker",  {500, 500, 13, 11, 4}},
    {"synth6",      {32, 32, 32, 32, 16, 16}},
    {"synth7",      {16, 16, 16, 16, 16, 16, 8}},
};

static std::vector<st> strides(std::vector<st> const& n)
{
    auto w = std::vector<st>(n.size(), 1);
    for(st r = 1; r < n.size(); ++r) w[r] = w[r-1]*n[r-1];
    return w;
}

// Allocates n values and touches them in parallel, so the pages land on the NUMA node of the bound threads.
static std::unique_ptr<double[]> first_touch(st n, double value)
{
    auto v = std::unique_ptr<double[]>(new double[n]);
    #pragma omp parallel for schedule(static)
    for(st i = 0; i < n; ++i) v[i] = value;
    return v;
}

// Two ranks per mode: 10 % and 25 % of the mode, at least min(4, n), without duplicates.
static std::vector<st> ranks(st n)
{
    auto r = std::vector<st>{};
    for(auto f : {0.10, 0.25}){
        auto const m = std::clamp<st>(st(f*double(n)+0.5), std::min<st>(4, n), n);
        if(std::find(r.begin(), r.end(), m) == r.end()) r.push_back(m);
    }
    return r;
}

struct timing { double median, min, max; };

// Runs one warm-up and reps timed executions.
static timing time_of(detail::plan const& pl, detail::config const& cf, double const* a, double const* b, double* c, int reps)
{
    detail::execute(pl, cf, a, b, c);
    auto t = std::vector<double>{};
    for(int r = 0; r < reps; ++r){
        auto const start = std::chrono::steady_clock::now();
        detail::execute(pl, cf, a, b, c);
        t.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    }
    std::sort(t.begin(), t.end());
    return {t[t.size()/2], t.front(), t.back()};
}

int main(int argc, char** argv)
{
    auto const mode   = std::string(argc > 1 ? argv[1] : "count");
    auto const reps   = argc > 2 ? std::atoi(argv[2]) : 7;
    auto const filter = std::string(argc > 3 ? argv[3] : "");
    auto const cores  = detail::cores;
    std::printf("# cores=%u places=%d reps=%d\n", cores, omp_get_num_places(), reps);
    std::printf("shape,p,q,case,fused,m,calls,rows,k,n,loop,blas,chunks,median_ms,min_ms,max_ms,gflops\n");

    auto measurements = 0ul;
    auto work = 0.0;
    for(auto const& sh : shapes){
        if(!filter.empty() && std::string(sh.name).find(filter) == std::string::npos) continue;
        auto const p    = unsigned(sh.n.size());
        auto const pia  = [&]{ auto v = std::vector<st>(p); std::iota(v.begin(), v.end(), st{1}); return v; }();
        auto const wa   = strides(sh.n);
        auto const size = std::accumulate(sh.n.begin(), sh.n.end(), st{1}, std::multiplies<>());
        auto const a    = mode == "run" ? first_touch(size, 1.0) : nullptr;

        for(unsigned q = 1; q <= p; ++q)
        for(auto m : ranks(sh.n[q-1])){
            auto const nb  = std::vector<st>{m, sh.n[q-1]};
            auto const pib = std::vector<st>{1, 2};
            auto nc = sh.n; nc[q-1] = m;
            auto const wc    = strides(nc);
            auto const csize = std::accumulate(nc.begin(), nc.end(), st{1}, std::multiplies<>());
            auto const b     = mode == "run" ? first_touch(m*sh.n[q-1], 1.0) : nullptr;
            auto const c     = mode == "run" ? first_touch(csize, 0.0) : nullptr;
            auto const flop  = 2.0 * double(size) * double(m);

            auto const qh     = detail::inverse_mode(pia.begin(), pia.end(), q);
            auto const case8  = detail::is_case<8>(p, q, pia.data());
            auto const case67 = detail::is_case<6>(p, q, pia.data()) || detail::is_case<7>(p, q, pia.data());
            auto const max_fused = case8 ? unsigned(qh-1) : 1u;

            for(unsigned fused = 1; fused <= max_fused; ++fused)
            for(unsigned loop = cores; loop >= 1; loop /= 2){
                auto const blas   = cores / loop;
                auto const chunks = case67 ? loop : 1u;
                auto const pl = detail::plan(fused, q, p, sh.n.data(), wa.data(), pia.data(), nb.data(), pib.data(), nc.data(), wc.data(), chunks);
                if(loop > 1 && pl.calls() < loop) continue;   // loop threads would idle
                ++measurements;
                work += flop * (reps + 1);
                if(mode != "run") continue;
                auto const cf = detail::config{loop, blas, loop > 1 ? detail::schedule::loop : detail::schedule::sequential};
                auto const t  = time_of(pl, cf, a.get(), b.get(), c.get(), reps);
                std::printf("%s,%u,%u,%s,%u,%zu,%zu,%zu,%zu,%zu,%u,%u,%u,%.4f,%.4f,%.4f,%.2f\n",
                    sh.name, p, q, case8 ? "8" : case67 ? "6/7" : "1-5", case8 ? fused : 0u, m, pl.calls(),
                    case8 ? pl.rows() : 0ul, sh.n[q-1], m, loop, blas, chunks,
                    t.median*1e3, t.min*1e3, t.max*1e3, flop / t.median * 1e-9);
                std::fflush(stdout);
            }
        }
    }
    std::printf("# measurements=%lu work=%.1f TFLOP\n", measurements, work*1e-12);
}
