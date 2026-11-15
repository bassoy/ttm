// Experiment: why do short calls get slower after the cold flush, the cache or the thread teams?
// Times one tiny ttm (32 calls of a 64 x 8 x 8 gemm) per configuration in four sequences:
// back to back, after an empty parallel region of all cores (teams change, data stays in cache),
// after the cache flush of splits (teams change and data is cold), and after the flush followed by
// the warm-up of splits with WARM=1 (data is cold, teams are ready). Median of 300 calls in us.
// Usage: teams, OMP_PLACES=cores and OMP_PROC_BIND=spread,close come from the caller.
#include <tlib/ttm.h>
#include "../flush/flush.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

using namespace tlib::ttm;

int main()
{
    auto const cores = detail::cores;
    auto const na = std::vector<st>{64, 8, 32}, pia = std::vector<st>{1, 2, 3};
    auto const nb = std::vector<st>{8, 8}, pib = std::vector<st>{1, 2};
    auto const wa = detail::generate_strides(na, pia);
    auto a = std::vector<double>(64*8*32, 1.0), b = std::vector<double>(64, 1.0), c = std::vector<double>(64*8*32);
    auto const pl = detail::plan(1u, 2u, 3u, na.data(), wa.data(), pia.data(), nb.data(), pib.data(), na.data(), wa.data());
    auto flush = cache_flush{};

    auto const median = [&](detail::config const& cf, auto before){
        auto t = std::vector<double>{};
        for(int i = 0; i < 300; ++i){
            before();
            auto const start = std::chrono::steady_clock::now();
            detail::execute(pl, cf, a.data(), b.data(), c.data());
            t.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()*1e6);
        }
        std::sort(t.begin(), t.end());
        return t[t.size()/2];
    };
    auto const nothing = []{};
    auto const empty   = [&]{ volatile int x = 0;
        #pragma omp parallel num_threads(cores)
        { x = 1; }
    };
    auto const flushed = [&]{ flush(cores); };
    // the warm-up of splits.cpp with WARM=1: a tiny ttm with the same configuration on its own data
    auto const dpi = std::vector<st>{1, 2, 3}, dnb = std::vector<st>{2, 2}, dpib = std::vector<st>{1, 2};
    auto db = std::vector<double>(4, 1.0);
    auto const flushed_warm = [&](detail::config const& cf){
        auto const dn = std::vector<st>{8, 2, std::max<st>(cf.loop_threads, 1)};
        auto const dw = detail::generate_strides(dn, dpi);
        auto da = std::vector<double>(16*dn[2], 1.0), dc = std::vector<double>(16*dn[2]);
        auto const dpl = detail::plan(1u, 2u, 3u, dn.data(), dw.data(), dpi.data(), dnb.data(), dpib.data(), dn.data(), dw.data());
        return median(cf, [&, da, dc, dpl]() mutable { flush(cores); detail::execute(dpl, cf, da.data(), db.data(), dc.data()); });
    };

    using S = detail::schedule; using P = detail::placement;
    auto const h = cores/2;
    auto const configs = std::vector<std::pair<std::string, detail::config>>{
        {std::to_string(cores) + " x 1",         {cores, 1, S::loop}},
        {std::to_string(h) + " x 2",             {h, 2, S::loop}},
        {"1 x " + std::to_string(cores),         {1, cores, S::sequential}},
        {std::to_string(h) + " x 1 spread",      {h, 1, S::loop}},
        {std::to_string(h) + " x 1 compact",     {h, 1, S::loop, true, P::compact}},
        {"1 x " + std::to_string(h) + " spread", {1, h, S::sequential}},
        {"1 x 1",                                {1, 1, S::sequential}}};

    std::printf("# cores=%u places=%d, ttm with 32 calls of a 64 x 8 x 8 gemm, median of 300 calls in us\n", cores, omp_get_num_places());
    std::printf("configuration,back_to_back,after_empty_region,after_flush,after_flush_warm\n");
    for(auto const& [name, cf] : configs)
        std::printf("%s,%.1f,%.1f,%.1f,%.1f\n", name.c_str(), median(cf, nothing), median(cf, empty), median(cf, flushed), flushed_warm(cf));
}
