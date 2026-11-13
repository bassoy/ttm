// Experiment: does a BLAS thread count set by inner_blas_threads leak into later parallel regions?
// Uses the helpers of ttm.h. Environment: PL (loop threads), PB (blas threads), N, REPS
#include <tlib/detail/ttm.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <dirent.h>
#include <fstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <sys/syscall.h>

using namespace tlib::ttm::detail;

static int env(const char* name, int fallback){ auto v = std::getenv(name); return v ? std::atoi(v) : fallback; }

// counts the threads of the process that are running or runnable
static int running_threads()
{
    int n = 0;
    auto dir = opendir("/proc/self/task");
    for(auto e = readdir(dir); e; e = readdir(dir)){
        if(e->d_name[0] == '.') continue;
        auto stat = std::ifstream(std::string("/proc/self/task/") + e->d_name + "/stat");
        auto line = std::string{};
        std::getline(stat, line);
        auto pos = line.rfind(')');
        if(pos != std::string::npos && line[pos+2] == 'R') ++n;
    }
    closedir(dir);
    return n;
}

struct sampler
{
    std::atomic<bool> stop{false};
    std::atomic<int>  peak{0};
    std::thread t{[this]{ while(!stop){ int r = running_threads()-1; if(r > peak) peak = r; std::this_thread::sleep_for(std::chrono::microseconds(100)); } }};
    int finish(){ stop = true; t.join(); return peak; }
};

static int n, reps;
static std::vector<double> A, B, C;

static void work(int id)
{
    for(int r = 0; r < reps; ++r)
        gemm_col::run(A.data(), B.data(), C.data()+std::size_t(id)*n*n, n,n,n, n,n,n);
}

static void report(const char* phase, int pl, int const* blas, long const* tid, int peak)
{
    std::printf("  %-34s levels=%d main_blas=%d |", phase, omp_get_max_active_levels(), int(get_blas_threads()));
    for(int i = 0; i < pl; ++i) std::printf(" t%d(tid %ld)=%d", i, tid[i], blas[i]);
    std::printf(" | peak running=%d\n", peak);
}

// plain region as in par-loop, but without setting the BLAS threads
static void plain_region(const char* phase, int pl)
{
    int blas[16]; long tid[16];
    auto s = sampler{};
    #pragma omp parallel num_threads(pl)
    {
        int const id = omp_get_thread_num();
        blas[id] = int(get_blas_threads()); tid[id] = syscall(SYS_gettid);
        work(id);
    }
    report(phase, pl, blas, tid, s.finish());
}

int main()
{
    int const pl = env("PL", 2), pb = env("PB", 2);
    n = env("N", 384); reps = env("REPS", 6);
    A.assign(std::size_t(n)*n, 1.0); B = A; C.assign(std::size_t(pl)*n*n, 0.0);
    std::printf("cores=%u PL=%d PB=%d N=%d initial blas=%d\n", cores, pl, pb, n, int(get_blas_threads()));

    plain_region("1 plain region before split", pl);

    {
        int blas[16]; long tid[16];
        auto s = sampler{};
        auto const nested = nested_parallelism{};
        #pragma omp parallel num_threads(pl)
        {
            auto const inner = inner_blas_threads{unsigned(pb)};
            int const id = omp_get_thread_num();
            blas[id] = int(get_blas_threads()); tid[id] = syscall(SYS_gettid);
            work(id);
        }
        report("2 split region (inner_blas_threads)", pl, blas, tid, s.finish());
    }

    plain_region("3 plain region after split", pl);

    {
        auto s = sampler{};
        set_blas_threads_max();
        work(0);
        int blas[1] = {int(get_blas_threads())}; long tid[1] = {long(syscall(SYS_gettid))};
        report("4 par-blas on main (max)", 1, blas, tid, s.finish());
    }

    plain_region("5 plain region after par-blas", pl);

    // global or thread-local: thread 0 sets 3, thread 1 sets 1, then both read
    {
        int blas[16]; long tid[16];
        #pragma omp parallel num_threads(2)
        {
            int const id = omp_get_thread_num();
            set_blas_threads(id == 0 ? 3 : 1);
            #pragma omp barrier
            blas[id] = int(get_blas_threads()); tid[id] = syscall(SYS_gettid);
        }
        report("6 t0 sets 3, t1 sets 1, both read", 2, blas, tid, 0);
    }
    std::fflush(stdout);
    [[maybe_unused]] auto const listed = std::system(("grep -oE '[^ ]*(openblas|blis|mkl_intel_thread|mkl_gnu_thread|gomp|iomp5|libomp)[^ ]*\\.so[^ ]*' /proc/" + std::to_string(getpid()) + "/maps | sort -u | sed 's/^/  lib /'").c_str());
}
