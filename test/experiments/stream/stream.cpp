// Experiment: which memory bandwidth can T threads reach? This is the bound for the memory-bound
// calls of ttm (thin gemm) and for ttv (gemv), as STREAM measures it.
// Three arrays of n doubles each, far larger than all caches. The kernels are
//   read   s += a[i]          8 bytes per element
//   copy   c[i] = a[i]       16 bytes per element
//   triad  a[i] = b[i] + s*c[i]  24 bytes per element
// Bytes count as in STREAM, without the write-allocate traffic of the stores.
// The pages are first touched either by all cores (init=all, as splits.cpp with DATA=spread)
// or by the measuring team itself (init=own, the best case for T threads).
// Usage: stream [log2 n] [reps], OMP_PLACES=cores comes from the caller.
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

using st = std::size_t;

template<class F>
static void team(unsigned t, bool spread, F f)
{
    if(spread){
        #pragma omp parallel num_threads(t) proc_bind(spread)
        f();
    }
    else{
        #pragma omp parallel num_threads(t) proc_bind(close)
        f();
    }
}

int main(int argc, char** argv)
{
    auto const n     = st{1} << (argc > 1 ? std::atoi(argv[1]) : 26);
    auto const reps  = argc > 2 ? std::atoi(argv[2]) : 10;
    auto const cores = unsigned(omp_get_num_places());
    auto a = std::unique_ptr<double[]>(new double[n]);
    auto b = std::unique_ptr<double[]>(new double[n]);
    auto c = std::unique_ptr<double[]>(new double[n]);
    auto* const pa = a.get(); auto* const pb = b.get(); auto* const pc = c.get();
    auto volatile sink = 0.0;
    std::printf("# cores=%u places=%d reps=%d arrays=3 x %zu MB\n", cores, omp_get_num_places(), reps, (n*sizeof(double)) >> 20);
    std::printf("kernel,init,bind,threads,median_ms,min_ms,max_ms,gbs,best_gbs\n");

    auto threads = std::vector<unsigned>{};
    for(unsigned t = 1; t < cores; t *= 2) threads.push_back(t);
    if(cores >= 24) threads.push_back(cores*3/4);
    threads.push_back(cores);
    std::sort(threads.begin(), threads.end());

    auto const fill = [&](unsigned t, bool spread){
        team(t, spread, [&]{
            #pragma omp for schedule(static)
            for(st i = 0; i < n; ++i){ pa[i] = 1.0; pb[i] = 2.0; pc[i] = 0.5; }
        });
    };
    fill(cores, true);

    for(auto const init : {std::string("all"), std::string("own")})
    for(auto const spread : {true, false})
    for(auto const t : threads){
        if(init == "own") fill(t, spread);
        for(auto const kernel : {std::string("read"), std::string("copy"), std::string("triad")}){
            auto const bytes = double(n*sizeof(double)) * (kernel == "read" ? 1 : kernel == "copy" ? 2 : 3);
            auto times = std::vector<double>{};
            for(int r = 0; r <= reps; ++r){
                auto const start = std::chrono::steady_clock::now();
                if(kernel == "read"){
                    auto sum = 0.0;
                    team(t, spread, [&]{
                        #pragma omp for simd schedule(static) reduction(+:sum)
                        for(st i = 0; i < n; ++i) sum += pa[i];
                    });
                    sink = sink + sum;
                }
                else if(kernel == "copy")
                    team(t, spread, [&]{
                        #pragma omp for schedule(static)
                        for(st i = 0; i < n; ++i) pc[i] = pa[i];
                    });
                else
                    team(t, spread, [&]{
                        #pragma omp for schedule(static)
                        for(st i = 0; i < n; ++i) pa[i] = pb[i] + 0.5*pc[i];
                    });
                auto const time = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                if(r > 0) times.push_back(time);   // the first call builds the team and is not timed
            }
            std::sort(times.begin(), times.end());
            auto const med = times[times.size()/2];
            std::printf("%s,%s,%s,%u,%.3f,%.3f,%.3f,%.1f,%.1f\n", kernel.c_str(), init.c_str(), spread ? "spread" : "close", t,
                        med*1e3, times.front()*1e3, times.back()*1e3, bytes/med*1e-9, bytes/times.front()*1e-9);
            std::fflush(stdout);
        }
    }
    return sink == 0.0;
}
