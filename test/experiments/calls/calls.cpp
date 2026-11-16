// Experiment: what does one BLAS call cost beyond its arithmetic, when T BLAS threads run many calls in a row?
// The split 1 x T of ttm runs its gemm calls one after the other, each with T BLAS threads.
// On hpc2 that costs 12-30 us more per call with cpus 0-31 than with 0-63 (../repro).
// Per shape and T, the program times a sequence of calls on warm data and reports the time per call:
//   gemm   the same gemm C(M,N) = A(M,K) * B(N,K)' as in case 8, called calls times in a row
//   fork   an empty parallel region of T threads, the bare team cost of the OpenMP runtime
// Both sequences run once back to back and once right after the cache flush of splits, which uses all cores.
// Median over reps sequences.
// Usage: calls [calls] [reps], OMP_PLACES, OMP_PROC_BIND and KMP_BLOCKTIME come from the caller.
#include <tlib/ttm.h>
#include "../flush/flush.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace tlib::ttm;

extern "C" int kmp_get_blocktime();   // LLVM libomp, run.sh links it

int main(int argc, char** argv)
{
    auto const calls = argc > 1 ? std::atoi(argv[1]) : 1000;
    auto const reps  = argc > 2 ? std::atoi(argv[2]) : 7;
    auto const cores = detail::cores;
    auto flush = cache_flush{};
    auto const env = [](char const* name){ auto const v = std::getenv(name); return std::string(v ? v : "unset"); };
    std::printf("# cores=%u places=%d calls=%d reps=%d flush=%s %zu MB bind=%s blocktime=%d (KMP_BLOCKTIME=%s)\n",
        cores, omp_get_num_places(), calls, reps, flush.mode.c_str(), flush.size >> 20,
        env("OMP_PROC_BIND").c_str(), kmp_get_blocktime(), env("KMP_BLOCKTIME").c_str());
    std::printf("probe,m,k,n,threads,sequence,median_us,min_us,max_us\n");

    // times reps sequences of calls, before() runs untimed ahead of each sequence; returns us per call
    auto const per_call = [&](auto before, auto call){
        auto t = std::vector<double>{};
        for(int r = 0; r < reps; ++r){
            before();
            auto const start = std::chrono::steady_clock::now();
            for(int i = 0; i < calls; ++i)
                call();
            t.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()*1e6/calls);
        }
        std::sort(t.begin(), t.end());
        return std::vector<double>{t[t.size()/2], t.front(), t.back()};
    };
    auto const nothing = []{};
    auto const flushed = [&]{ flush(cores); };
    auto const print = [](char const* probe, st M, st K, st N, unsigned T, char const* seq, std::vector<double> const& r){
        std::printf("%s,%zu,%zu,%zu,%u,%s,%.2f,%.2f,%.2f\n", probe, M, K, N, T, seq, r[0], r[1], r[2]);
        std::fflush(stdout);
    };

    for(unsigned T = 1; T <= cores; T *= 2){
        auto const fork = [T]{ volatile int x = 0;
            #pragma omp parallel num_threads(T)
            { x = 1; }
        };
        print("fork", 0, 0, 0, T, "back_to_back", per_call(nothing, fork));
        print("fork", 0, 0, 0, T, "after_flush",  per_call(flushed, fork));
    }

    // shapes of the drift problems with many calls (../repro/drift.csv), M x K x N
    auto const shapes = std::vector<std::vector<st>>{{4096, 4, 4}, {32, 256, 4}, {256, 1024, 4}};
    for(auto const& s : shapes){
        auto const M = s[0], K = s[1], N = s[2];
        auto a = std::vector<double>(M*K, 1.0), b = std::vector<double>(N*K, 1.0), c = std::vector<double>(M*N, 0.0);
        auto const gemm = [&]{ detail::gemm_col_tr2::run<double>(a.data(), b.data(), c.data(), M, N, K, M, N, M); };
        for(unsigned T = 1; T <= cores; T *= 2){
            detail::set_blas_threads(T);
            gemm();
            print("gemm", M, K, N, T, "back_to_back", per_call(nothing, gemm));
            print("gemm", M, K, N, T, "after_flush",  per_call(flushed, gemm));
        }
    }
}
