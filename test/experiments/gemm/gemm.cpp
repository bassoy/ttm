// Experiment: how fast is one gemm of shape M x K x N with T BLAS threads?
// The surface GFLOP/s(M, K, N, T) explains the ttm splits: a split P_loop x P_blas runs
// about L / P_loop gemm calls in sequence per loop thread, each with P_blas threads.
// The gemm is C(M,N) = A(M,K) * B(N,K)' in column-major order, as in case 8 of ttm.
// Each timed call follows a flush of the caches of all cores (cold).
// Usage: gemm count|cold|throughput [reps], OMP_PLACES=cores and OMP_PROC_BIND=close come from the caller,
// so T threads take T neighbouring cores like the BLAS threads of one loop thread.
// throughput: all cores run one single-threaded gemm each on their own operands at the same time,
// which bounds what par-loop can reach. GFLOP/s counts the work of all cores.
#include <tlib/ttm.h>
#include "../flush/flush.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace tlib::ttm;

int main(int argc, char** argv)
{
    auto const mode  = std::string(argc > 1 ? argv[1] : "count");
    auto const reps  = argc > 2 ? std::atoi(argv[2]) : 5;
    auto const cores = detail::cores;
    auto flush = cache_flush{};
    std::printf("# cores=%u places=%d reps=%d flush=%s %zu MB\n", cores, omp_get_num_places(), reps, flush.mode.c_str(), flush.size >> 20);

    if(mode == "throughput"){
        std::printf("m,k,n,threads,median_ms,min_ms,max_ms,gflops\n");
        for(st M : {256, 1024, 4096, 16384}) for(st K : {16, 64, 256, 1024}) for(st N : {4, 16, 64, 256, 1024}){
            if(2.0*double(M*K*N) > 4e9) continue;                    // one thread needs at most about 0.1 s
            auto ops = std::vector<std::vector<double>>(3*cores);
            #pragma omp parallel num_threads(cores)
            {
                auto const i = 3*omp_get_thread_num();               // each thread touches its own operands first
                ops[i] = std::vector<double>(M*K, 1.0); ops[i+1] = std::vector<double>(N*K, 1.0); ops[i+2] = std::vector<double>(M*N, 0.0);
                detail::set_blas_threads(1);
            }
            auto const call = [&]{
                #pragma omp parallel num_threads(cores)
                {
                    auto const i = 3*omp_get_thread_num();
                    detail::gemm_col_tr2::run<double>(ops[i].data(), ops[i+1].data(), ops[i+2].data(), M, N, K, M, N, M);
                }
            };
            flush(cores);
            call();
            auto times = std::vector<double>{};
            for(int r = 0; r < reps; ++r){
                flush(cores);
                auto const start = std::chrono::steady_clock::now();
                call();
                times.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
            }
            std::sort(times.begin(), times.end());
            auto const med = times[times.size()/2];
            std::printf("%zu,%zu,%zu,%u,%.4f,%.4f,%.4f,%.2f\n", M, K, N, cores, med*1e3, times.front()*1e3, times.back()*1e3, 2.0*double(M*K*N)*cores/med*1e-9);
            std::fflush(stdout);
        }
        return 0;
    }
    std::printf("m,k,n,threads,median_ms,min_ms,max_ms,gflops\n");
    auto const Ms = std::vector<st>{16, 64, 256, 1024, 4096, 16384, 65536};
    auto const Ks = std::vector<st>{4, 16, 64, 256, 1024, 4096};
    auto const Ns = std::vector<st>{1, 4, 16, 64, 256, 1024};
    auto measurements = 0ul;
    for(auto M : Ms) for(auto K : Ks) for(auto N : Ns){
        if(M*K > (st{1} << 27) || M*N > (st{1} << 27)) continue;   // at most 1 GB per matrix
        if(2.0*double(M*K*N) > 4e10) continue;                      // one thread would need seconds per call
        auto a = std::vector<double>(M*K, 1.0), b = std::vector<double>(N*K, 1.0), c = std::vector<double>(M*N, 0.0);
        for(unsigned t = 1; t <= cores; t *= 2){
            ++measurements;
            if(mode != "cold") continue;
            detail::set_blas_threads(t);
            auto const call = [&]{ detail::gemm_col_tr2::run<double>(a.data(), b.data(), c.data(), M, N, K, M, N, M); };
            auto const operands = [&]{ flush(cores, {{a.data(), a.size()*sizeof(double)}, {b.data(), b.size()*sizeof(double)}, {c.data(), c.size()*sizeof(double)}}); };
            operands();
            call();
            auto times = std::vector<double>{};
            for(int r = 0; r < reps; ++r){
                operands();
                auto const start = std::chrono::steady_clock::now();
                call();
                times.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
            }
            std::sort(times.begin(), times.end());
            auto const med = times[times.size()/2];
            std::printf("%zu,%zu,%zu,%u,%.4f,%.4f,%.4f,%.2f\n", M, K, N, t, med*1e3, times.front()*1e3, times.back()*1e3, 2.0*double(M*K*N)/med*1e-9);
            std::fflush(stdout);
        }
    }
    std::printf("# measurements=%lu\n", measurements);
}
