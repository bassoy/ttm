// Experiment: how much does an inner parallel region cost in each OpenMP runtime?
// libgomp starts new threads for every nested region, LLVM libomp reuses them (see ../binding).
// Each of 2 loop threads opens reps empty inner regions with 2 threads, as a par-loop does around each gemm.
// Usage: overhead [reps]
#include <omp.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <mutex>
#include <unistd.h>
#include <sys/syscall.h>

static long tid() { return syscall(SYS_gettid); }

// Opens reps regions with 2 threads and records the thread id of the second thread.
static void regions(int reps, std::set<long>& seen, std::mutex& lock)
{
    for(int r = 0; r < reps; ++r){
        #pragma omp parallel num_threads(2)
        if(omp_get_thread_num() == 1){
            auto const guard = std::lock_guard{lock};
            seen.insert(tid());
        }
    }
}

// Returns the time per region in microseconds and counts the distinct threads that ran them.
// outer = 0 opens the regions at top level, outer > 0 inside a region with outer loop threads.
// A region with 1 thread counts as an enclosing region too, so top level needs its own path.
static double inner_regions(int outer, int reps, std::size_t& threads)
{
    auto seen = std::set<long>{};
    auto lock = std::mutex{};
    auto const start = std::chrono::steady_clock::now();
    if(outer == 0)
        regions(reps, seen, lock);
    else{
        #pragma omp parallel num_threads(outer)
        regions(reps, seen, lock);
    }
    auto const time = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
    threads = seen.size();
    return time / reps;
}

int main(int argc, char** argv)
{
    auto const reps = argc > 1 ? std::atoi(argv[1]) : 2000;
    omp_set_max_active_levels(2);
    std::size_t threads = 0;
    inner_regions(2, 10, threads);   // warm up the pool of the outer region

    // top level: no enclosing region, every runtime reuses its threads
    auto const top = inner_regions(0, reps, threads);
    std::printf("top level   : %8.2f us per region, %4zu distinct workers for %d regions\n", top, threads, reps);
    // inside a region with 1 thread, as a par-loop with 1 loop thread
    auto const one = inner_regions(1, reps, threads);
    std::printf("nested 1 x 2: %8.2f us per region, %4zu distinct workers for %d regions\n", one, threads, reps);
    // nested: 2 loop threads, each opens reps inner regions
    auto const nested = inner_regions(2, reps, threads);
    std::printf("nested 2 x 2: %8.2f us per region, %4zu distinct workers for %d regions\n", nested, threads, 2*reps);
}
