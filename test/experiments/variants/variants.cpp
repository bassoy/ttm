// Experiment: how many threads compute in each parallel variant of ttm?
// Single-threaded BLAS in the loop variants must keep the running threads at the number of cores.
// A sampler counts the running threads of the process every 0.2 ms while a variant runs.
// Usage: variants [reps]
#include <tlib/ttm.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <dirent.h>
#include <fstream>
#include <numeric>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>
#include <sys/syscall.h>

using namespace tlib::ttm;
using namespace std::chrono_literals;

// Returns the number of threads of the process in state R, without the calling thread.
static int running_threads(long self)
{
    int n = 0;
    auto dir = opendir("/proc/self/task");
    for(auto e = readdir(dir); e; e = readdir(dir)){
        auto const t = std::atol(e->d_name);
        if(t == 0 || t == self) continue;
        auto stat = std::ifstream(std::string("/proc/self/task/") + e->d_name + "/stat");
        auto line = std::string{};
        std::getline(stat, line);
        auto const name_end = line.rfind(')');
        if(name_end != std::string::npos && line[name_end+2] == 'R') ++n;
    }
    closedir(dir);
    return n;
}

// Counts the running threads while it lives and reports the peak and the mean.
class sampler
{
public:
    sampler() : thread_([this]{
        auto const self = syscall(SYS_gettid);
        while(!stop_){
            auto const n = running_threads(self);
            peak_ = std::max(peak_, n);
            sum_ += n; ++samples_;
            std::this_thread::sleep_for(200us);
        }
    }) {}

    void finish(const char* name)
    {
        stop_ = true;
        thread_.join();
        std::printf("  %-34s peak=%d mean=%.2f\n", name, peak_, samples_ ? double(sum_)/samples_ : 0.0);
    }

private:
    std::atomic<bool> stop_{false};
    int peak_ = 0;
    long sum_ = 0, samples_ = 0;
    std::thread thread_;
};

int main(int argc, char** argv)
{
    auto const reps = argc > 1 ? std::atoi(argv[1]) : 3;

    // case 8: order 4, contraction mode 2, first-order layout
    using st = std::size_t;
    auto const p = 4u, q = 2u;
    auto const na  = std::vector<st>{400, 400, 16, 16};
    auto const m   = st(400);
    auto const pia = std::vector<st>{1, 2, 3, 4};
    auto nc = na; nc[q-1] = m;
    auto const nb  = std::vector<st>{m, na[q-1]};
    auto const pib = std::vector<st>{1, 2};
    auto const strides = [](std::vector<st> const& n){ auto w = std::vector<st>(n.size(), 1); for(st r = 1; r < n.size(); ++r) w[r] = w[r-1]*n[r-1]; return w; };
    auto const wa = strides(na), wc = strides(nc);
    auto const size = [](std::vector<st> const& n){ return std::accumulate(n.begin(), n.end(), st(1), std::multiplies<>()); };
    auto A = std::vector<double>(size(na), 1.0), B = std::vector<double>(size(nb), 1.0), C = std::vector<double>(size(nc), 0.0);

    std::printf("cores=%u, case 8 with na=(400,400,16,16), q=2, m=400\n", detail::cores);
    auto const run = [&](const char* name, auto ep, auto sp, auto fp){
        auto s = sampler{};
        for(int r = 0; r < reps; ++r)
            tlib::ttm::ttm(ep, sp, fp, q, p, A.data(), na.data(), wa.data(), pia.data(), B.data(), nb.data(), pib.data(), C.data(), nc.data(), wc.data());
        s.finish(name);
        std::this_thread::sleep_for(300ms);   // idle threads of the last variant fall asleep
    };

    run("sequential slice",             parallel_policy::sequential_t{},      slicing_policy::slice_t{},     fusion_policy::none_t{});
    run("par-blas slice",               parallel_policy::parallel_blas_t{},   slicing_policy::slice_t{},     fusion_policy::none_t{});
    run("par-blas subtensor",           parallel_policy::parallel_blas_t{},   slicing_policy::subtensor_t{}, fusion_policy::none_t{});
    run("par-loop slice outer",         parallel_policy::parallel_loop_t{},   slicing_policy::slice_t{},     fusion_policy::outer_t{});
    run("par-loop slice all",           parallel_policy::parallel_loop_t{},   slicing_policy::slice_t{},     fusion_policy::all_t{});
    run("par-loop subtensor all",       parallel_policy::parallel_loop_t{},   slicing_policy::subtensor_t{}, fusion_policy::all_t{});
    run("taskloop slice",               parallel_policy::parallel_taskloop_t{}, slicing_policy::slice_t{},   fusion_policy::none_t{});
    run("task slice",                   parallel_policy::parallel_task_t{},   slicing_policy::slice_t{},     fusion_policy::none_t{});
    run("par-loop-blas slice all",      parallel_policy::parallel_loop_blas_t{}, slicing_policy::slice_t{},  fusion_policy::all_t{});
    run("par-loop-blas subtensor all",  parallel_policy::parallel_loop_blas_t{}, slicing_policy::subtensor_t{}, fusion_policy::all_t{});
}
