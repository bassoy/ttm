// Experiment: where do the threads of a ttm with T < P threads run, placed spread or compact?
// Runs one case-8 ttm repeatedly through plan and execute for every split of T = P/2 and P/4.
// A sampler thread reads /proc/self/task/*/stat every millisecond and counts on which CPU each
// running thread was. It prints the CPUs that held a running thread in at least 5 % of the samples.
// Usage: placement, OMP_PLACES=cores and OMP_PROC_BIND=spread,close come from the caller.
#include <tlib/ttm.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <dirent.h>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <sys/syscall.h>
#include <vector>

using namespace tlib::ttm;
using st = std::size_t;

// Samples the CPU of every running thread of this process except the sampler itself.
class sampler
{
public:
    void start()
    {
        counts_.clear(); samples_ = 0; stop_ = false;
        thread_ = std::thread([this]{
            auto const self = std::to_string(syscall(SYS_gettid));
            while(!stop_){
                auto dir = opendir("/proc/self/task");
                for(auto e = readdir(dir); e; e = readdir(dir)){
                    auto const tid = std::string(e->d_name);
                    if(tid == "." || tid == ".." || tid == self) continue;
                    auto line = std::string{};
                    std::getline(std::ifstream("/proc/self/task/" + tid + "/stat"), line);
                    auto in = std::istringstream(line.substr(line.rfind(')') + 2));
                    auto field = std::string{};
                    auto state = std::string{}; in >> state;
                    for(int i = 4; i < 39; ++i) in >> field;     // field 39 is the CPU
                    int cpu = -1; in >> cpu;
                    if(state == "R") ++counts_[cpu];
                }
                closedir(dir);
                ++samples_;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        });
    }

    std::string stop()
    {
        stop_ = true;
        thread_.join();
        auto out = std::string{};
        for(auto [cpu, n] : counts_)
            if(n * 20 >= samples_) out += std::to_string(cpu) + " ";
        return out;
    }

private:
    std::thread thread_;
    std::atomic<bool> stop_ = false;
    std::map<int, long> counts_;
    long samples_ = 0;
};

int main()
{
    auto const cores = detail::cores;
    std::printf("# cores=%u places=%d\n", cores, omp_get_num_places());

    // case 8 with q = 2: 1024 calls of a 512 x 64 x 64 gemm
    auto const na = std::vector<st>{512, 64, 1024}, pia = std::vector<st>{1, 2, 3};
    auto const nb = std::vector<st>{64, 64}, pib = std::vector<st>{1, 2};
    auto const nc = std::vector<st>{512, 64, 1024};
    auto const wa = detail::generate_strides(na, pia), wc = detail::generate_strides(nc, pia);
    auto const a = std::vector<double>(512*64*1024, 1.0), b = std::vector<double>(64*64, 1.0);
    auto c = std::vector<double>(512*64*1024);
    auto const pl = detail::plan(1u, 2u, 3u, na.data(), wa.data(), pia.data(), nb.data(), pib.data(), nc.data(), wc.data());

    auto probe = sampler{};
    for(unsigned threads : {cores/2, cores/4}){
        if(threads < 2) continue;
        for(unsigned loop = threads; loop >= 1; loop /= 2)
        for(auto place : {detail::placement::spread, detail::placement::compact}){
            auto const cf = detail::config{loop, threads/loop, loop > 1 ? detail::schedule::loop : detail::schedule::sequential, true, place};
            detail::execute(pl, cf, a.data(), b.data(), c.data());
            std::this_thread::sleep_for(std::chrono::milliseconds(300));   // threads of the last split stop spinning
            probe.start();
            auto const start = std::chrono::steady_clock::now();
            while(std::chrono::steady_clock::now() - start < std::chrono::milliseconds(1500))
                detail::execute(pl, cf, a.data(), b.data(), c.data());
            std::printf("%2u x %2u %-7s cpus: %s\n", loop, threads/loop, place == detail::placement::spread ? "spread" : "compact", probe.stop().c_str());
            std::fflush(stdout);
        }
    }
}
