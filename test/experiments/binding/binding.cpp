// Experiment: do the BLAS threads of a loop thread stay in the block of their loop thread?
// 2 loop threads x 2 BLAS threads with the helpers of ttm.h (nested_parallelism, inner_blas_threads, gemm_col).
//
// Usage: binding none|threads|cores [n] [reps]
//   none           no places, as in the old measurements
//   threads|cores  the program sets OMP_PLACES=<mode> and OMP_PROC_BIND=spread,close and restarts itself (option A)
//
// Phases: 0 only T0 calls gemm, 1 only T1 calls gemm, 2 both call gemm.
// A sampler thread records every running thread with its affinity mask and CPU per phase.
#include <tlib/detail/ttm.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <dirent.h>
#include <dlfcn.h>
#include <fstream>
#include <map>
#include <mutex>
#include <sched.h>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <sys/syscall.h>

using namespace tlib::ttm::detail;
using namespace std::chrono_literals;

// ---------- threads and CPUs

// Returns the Linux thread id, which /proc and sched_getaffinity use.
static long tid() { return syscall(SYS_gettid); }

// Holds a set of CPUs, as the kernel stores it for the affinity of a thread.
class cpu_set
{
public:
    cpu_set() { CPU_ZERO(&set_); }

    // Returns the CPUs on which thread t may run, or an empty set if the thread has ended.
    static cpu_set of_thread(long t)
    {
        auto s = cpu_set{};
        sched_getaffinity(pid_t(t), sizeof s.set_, &s.set_);
        return s;
    }

    // Parses a list such as 0,1,2,3.
    static cpu_set from_list(std::string const& list)
    {
        auto s = cpu_set{};
        auto in = std::istringstream(list);
        for(auto c = std::string{}; std::getline(in, c, ',');) CPU_SET(std::stoi(c), &s.set_);
        return s;
    }

    // Binds the calling thread to these CPUs.
    void bind_this_thread() const { sched_setaffinity(0, sizeof set_, &set_); }

    // Returns the CPUs as a list such as 0,1,2,3.
    std::string list() const
    {
        auto s = std::string{};
        for(int c = 0; c < CPU_SETSIZE; ++c)
            if(CPU_ISSET(c, &set_)) s += (s.empty() ? "" : ",") + std::to_string(c);
        return s;
    }

    // Returns the CPUs in braces such as {0,1}.
    std::string str() const { return "{" + list() + "}"; }

private:
    cpu_set_t set_;
};

// Returns the CPUs of the process before the binding.
// OpenMP binds the main thread already before main, so the first start passes the CPUs in PROBE_CPUS.
static cpu_set process_cpus()
{
    auto const env = std::getenv("PROBE_CPUS");
    return env ? cpu_set::from_list(env) : cpu_set::of_thread(tid());
}

// Lets the loop threads run the phases one after another.
// A waiting thread sleeps, so it does not appear as running in the sampler, unlike a thread in an OpenMP barrier.
class phase_gate
{
public:
    // Sleeps until phase p may start.
    void wait_for(int p) const { while(turn_ != p) std::this_thread::sleep_for(1ms); }

    // Lets the next phase start.
    void next() { ++turn_; }

    // Waits until the idle threads of the last phase fall asleep.
    static void settle() { std::this_thread::sleep_for(400ms); }

private:
    std::atomic<int> turn_{0};
};

// ---------- option A: set places and binding, then restart so that OpenMP reads them at startup

// Sets the places and the binding and starts the same program again.
// OpenMP reads OMP_PLACES and OMP_PROC_BIND only at startup, and no function can set them later.
static void restart_with_places(std::string const& mode, char** argv)
{
    setenv("PROBE_CPUS", process_cpus().list().c_str(), 1);
    setenv("OMP_PLACES", mode.c_str(), 1);
    setenv("OMP_PROC_BIND", "spread,close", 1);
    execv("/proc/self/exe", argv);
    std::perror("execv");
    std::exit(1);
}

// Prints the OpenMP library that runs the parallel regions, the places and the mask of the main thread.
static void print_runtime(std::string const& mode)
{
    auto const env = [](const char* name){ auto v = std::getenv(name); return v ? v : "-"; };
    auto const library = [](const char* symbol){
        Dl_info info{};
        auto const p = dlsym(RTLD_DEFAULT, symbol);
        return p && dladdr(p, &info) && info.dli_fname ? info.dli_fname : "not found";
    };
    std::printf("mode=%s OMP_PLACES=%s OMP_PROC_BIND=%s\n", mode.c_str(), env("OMP_PLACES"), env("OMP_PROC_BIND"));
    std::printf("GOMP_parallel from %s\n", library("GOMP_parallel"));
    std::printf("places=%d:", omp_get_num_places());
    for(int p = 0; p < omp_get_num_places(); ++p){
        int ids[CPU_SETSIZE]; omp_get_place_proc_ids(p, ids);
        std::printf(" [");
        for(int i = 0; i < omp_get_place_num_procs(p); ++i) std::printf(i ? ",%d" : "%d", ids[i]);
        std::printf("]");
    }
    std::printf("\nmain: tid=%ld mask=%s\n", tid(), cpu_set::of_thread(tid()).str().c_str());
}

// ---------- sampler: running threads with mask and CPU per phase

// Records every running thread with its mask and its CPU while phase is at least 0.
// The sampler runs in its own thread and reads /proc every 0.5 ms.
class sampler
{
public:
    std::atomic<int> phase{-1};   // -1: record nothing

    sampler() : thread_([this]{ loop(); }) {}

    // Stops the sampler and prints each thread per phase, the masks and CPUs in percent of its samples.
    void print()
    {
        stop_ = true;
        thread_.join();
        const char* names[] = {"gemm only in T0", "gemm only in T1", "gemm in T0 and T1"};
        for(auto const& [p, threads] : record_){
            std::printf("phase %d (%s): running threads\n", p, names[p]);
            for(auto const& [t, s] : threads){
                if(s.samples < 5) continue;   // threads that only woke up briefly
                std::printf("  tid=%ld samples=%d masks:", t, s.samples);
                for(auto const& [m, k] : s.masks) std::printf(" %s(%d%%)", m.c_str(), 100*k/s.samples);
                std::printf(" cpus:");
                for(auto const& [c, k] : s.cpus) std::printf(" %d(%d%%)", c, 100*k/s.samples);
                std::printf("\n");
            }
        }
    }

private:
    struct seen { std::map<std::string,int> masks; std::map<int,int> cpus; int samples = 0; };

    // Polls until print() stops it.
    void loop()
    {
        // the sampler must not share the place of the main thread
        process_cpus().bind_this_thread();
        auto const self = tid();
        while(!stop_){
            if(auto const p = phase.load(); p >= 0) sample(p, self);
            std::this_thread::sleep_for(500us);
        }
    }

    // Reads the state, the CPU and the mask of all threads of the process.
    // Field 3 of /proc/<pid>/task/<tid>/stat holds the state, field 39 holds the CPU of the last run.
    void sample(int p, long self)
    {
        auto dir = opendir("/proc/self/task");
        for(auto e = readdir(dir); e; e = readdir(dir)){
            auto const t = std::atol(e->d_name);
            if(t == 0 || t == self) continue;
            auto stat = std::ifstream(std::string("/proc/self/task/") + e->d_name + "/stat");
            auto line = std::string{};
            std::getline(stat, line);
            auto const name_end = line.rfind(')');                  // the thread name may contain blanks
            if(name_end == std::string::npos || line[name_end+2] != 'R') continue;
            auto fields = std::istringstream(line.substr(name_end+2));
            auto cpu = std::string{};
            for(int field = 3; field <= 39 && fields >> cpu; ++field) {}   // field 39: CPU of the last run
            auto& s = record_[p][t];
            ++s.masks[cpu_set::of_thread(t).str()];
            ++s.cpus[std::stoi(cpu)];
            ++s.samples;
        }
        closedir(dir);
    }

    std::map<int, std::map<long, seen>> record_;   // phase -> tid -> seen
    std::atomic<bool> stop_{false};
    std::thread thread_;
};

// ---------- workload: reps gemm calls with n x n matrices, each loop thread writes its own C

// Holds A, B and one C per loop thread.
struct workload
{
    int n, reps;
    std::vector<double> A = std::vector<double>(std::size_t(n)*n, 1.0);
    std::vector<double> B = std::vector<double>(std::size_t(n)*n, 1.0);
    std::vector<double> C = std::vector<double>(std::size_t(2)*n*n, 0.0);

    // Calls gemm reps times, gemm runs with the BLAS threads of the calling thread.
    void run(int loop_thread)
    {
        for(int r = 0; r < reps; ++r)
            gemm_col::run(A.data(), B.data(), C.data()+std::size_t(loop_thread)*n*n, n,n,n, n,n,n);
    }
};

// Starts 2 loop threads, prints their places and lets them call gemm in three phases.
int main(int argc, char** argv)
{
    auto const mode = std::string(argc > 1 ? argv[1] : "none");
    if(mode != "none" && !std::getenv("OMP_PLACES"))
        restart_with_places(mode, argv);

    print_runtime(mode);
    // n makes one gemm long enough for the sampler to see its BLAS threads running.
    // reps makes each phase last about one second, so each thread collects many samples.
    auto const n    = argc > 2 ? std::atoi(argv[2]) : 1200;
    auto const reps = argc > 3 ? std::atoi(argv[3]) : 15;
    auto work = workload{n, reps};
    auto record = sampler{};
    auto print_lock = std::mutex{};
    auto gate = phase_gate{};

    // Enables nested regions for the BLAS threads and disables MKL dynamic until the end of main.
    auto const nested = nested_parallelism{};
    #pragma omp parallel num_threads(2)
    {
        auto const me = omp_get_thread_num();
        {
            int part[CPU_SETSIZE]; omp_get_partition_place_nums(part);
            auto const lock = std::lock_guard{print_lock};
            std::printf("loop T%d: tid=%ld place=%d partition=[", me, tid(), omp_get_place_num());
            for(int i = 0; i < omp_get_partition_num_places(); ++i) std::printf(i ? ",%d" : "%d", part[i]);
            std::printf("] mask=%s\n", cpu_set::of_thread(tid()).str().c_str());
        }

        // control: an inner OpenMP region without BLAS
        #pragma omp parallel num_threads(2)
        {
            auto const lock = std::lock_guard{print_lock};
            std::printf("  omp inner of T%d: tid=%ld place=%d mask=%s\n", me, tid(), omp_get_place_num(), cpu_set::of_thread(tid()).str().c_str());
        }

        // Gives each loop thread 2 BLAS threads.
        auto const inner = inner_blas_threads{2};

        // phases 0 and 1: loop thread p calls gemm, the other one sleeps and does not spin
        for(int p = 0; p < 2; ++p){
            gate.wait_for(p);
            if(me != p) continue;
            gate.settle();
            record.phase = p;
            work.run(me);
            record.phase = -1;
            gate.next();
        }

        // phase 2: both loop threads call gemm
        // One thread waits in settle, the barrier at the end of single lets both threads start together.
        gate.wait_for(2);
        #pragma omp single
        {
            gate.settle();
            record.phase = 2;
        }
        work.run(me);
    }
    record.phase = -1;
    record.print();
}
