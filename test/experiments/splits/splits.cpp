// Experiment: do splits P_loop x P_blas inside the corners beat par-loop (P x 1) and par-blas (1 x P)?
// Runs ttm through plan and execute, every number of fused modes in case 8, chunks = P_loop in cases 6
// and 7, and every power-of-two split of the cores. Prints one CSV line per configuration.
// Two sets of shapes:
//   sdr   SDRBench, TuckerMPI and synthetic shapes near their original sizes, every mode q, ranks of 10 and 25 %
//   grid  constructed shapes (a, b, K, L2) with q = 3: one fused mode gives b*L2 gemm calls of a x K x m,
//         two fused modes give L2 calls of (a*b) x K x m. The grid spans a, b, K, m and L2.
// Usage: splits count|run|cold [reps] [sdr|grid] [shape filter], OMP_PLACES and OMP_PROC_BIND come from the caller.
//   count  prints the number of measurements and the total work without running them
//   run    measures warm: repeated calls on the same data, short calls in batches of at least 5 ms
//   cold   flushes the caches of all cores before every timed call, which then runs alone
#include <tlib/ttm.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <dirent.h>
#include <fstream>
#include <memory>
#include <set>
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

struct problem { std::string name; std::vector<st> n; unsigned q; st m; };

// SDRBench and synthetic shapes with every mode and two ranks per mode.
static std::vector<problem> sdr_problems()
{
    auto ps = std::vector<problem>{};
    for(auto const& sh : shapes)
        for(unsigned q = 1; q <= sh.n.size(); ++q)
            for(auto f : {0.10, 0.25}){
                auto const n = sh.n[q-1];
                auto const m = std::clamp<st>(st(f*double(n)+0.5), std::min<st>(4, n), n);
                if(ps.empty() || ps.back().name != sh.name || ps.back().q != q || ps.back().m != m)
                    ps.push_back({sh.name, sh.n, q, m});
            }
    return ps;
}

// Constructed shapes (a, b, K, L2) with q = 3, at most 128 M elements (1 GB in double).
static std::vector<problem> grid_problems()
{
    auto ps = std::vector<problem>{};
    for(st a : {64, 512}) for(st b : {4, 32}) for(st k : {16, 128}) for(st m : {1, 8, 64}) for(st l : {1, 4, 16, 64, 256})
        if(a*b*k*l <= (st{1} << 27))
            ps.push_back({"a" + std::to_string(a) + "-b" + std::to_string(b) + "-k" + std::to_string(k) + "-l" + std::to_string(l) + ",", {a, b, k, l}, 3u, m});
    return ps;
}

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

// Sums the L2 and L3 caches of all CPUs once per cache instance, read from /sys.
static st cache_bytes()
{
    auto seen = std::set<std::string>{};
    auto total = st{0};
    auto dir = opendir("/sys/devices/system/cpu");
    for(auto e = readdir(dir); e; e = readdir(dir)){
        auto const cpu = std::string(e->d_name);
        if(cpu.rfind("cpu", 0) != 0 || cpu.size() < 4 || !std::isdigit(cpu[3])) continue;
        for(int i = 0; i < 8; ++i){
            auto const base = "/sys/devices/system/cpu/" + cpu + "/cache/index" + std::to_string(i) + "/";
            auto level = 0; auto shared = std::string{}; auto size = std::string{};
            if(!(std::ifstream(base + "level") >> level) || level < 2) continue;
            std::ifstream(base + "shared_cpu_list") >> shared;
            std::ifstream(base + "size") >> size;
            if(!seen.insert(std::to_string(level) + ":" + shared).second) continue;
            auto bytes = st(std::stoul(size));
            if(size.back() == 'K') bytes <<= 10;
            if(size.back() == 'M') bytes <<= 20;
            total += bytes;
        }
    }
    closedir(dir);
    return total;
}

// Every bound thread reads and writes its own part of a buffer of twice all L2 and L3 caches,
// so no core keeps data of the last call in its caches.
struct cache_flush
{
    st size = std::max<st>(2*cache_bytes(), st{64} << 20);
    std::unique_ptr<char[]> buffer = std::unique_ptr<char[]>(new char[size]);
    void operator()(unsigned threads)
    {
        auto* const p = buffer.get();
        auto const n = size;
        #pragma omp parallel for schedule(static) num_threads(threads)
        for(st i = 0; i < n; i += 64)
            p[i] = char(p[i] + 1);
    }
};

struct timing { double median, min, max; };

// Runs one warm-up and reps timed batches. A batch repeats the call until it takes at least 5 ms,
// so short calls stay above the resolution of the clock. Returns the time per call.
static timing time_of(detail::plan const& pl, detail::config const& cf, double const* a, double const* b, double* c, int reps)
{
    using clock = std::chrono::steady_clock;
    auto const seconds = [](auto d){ return std::chrono::duration<double>(d).count(); };
    auto start = clock::now();
    detail::execute(pl, cf, a, b, c);
    auto const once  = seconds(clock::now() - start);
    auto const calls = std::max(1, int(0.005 / std::max(once, 1e-9)));
    auto t = std::vector<double>{};
    for(int r = 0; r < reps; ++r){
        start = clock::now();
        for(int i = 0; i < calls; ++i)
            detail::execute(pl, cf, a, b, c);
        t.push_back(seconds(clock::now() - start) / calls);
    }
    std::sort(t.begin(), t.end());
    return {t[t.size()/2], t.front(), t.back()};
}

// Flushes the caches before one warm-up and before each of reps timed calls.
static timing time_cold(detail::plan const& pl, detail::config const& cf, double const* a, double const* b, double* c, int reps, cache_flush& flush, unsigned cores)
{
    using clock = std::chrono::steady_clock;
    flush(cores);
    detail::execute(pl, cf, a, b, c);
    auto t = std::vector<double>{};
    for(int r = 0; r < reps; ++r){
        flush(cores);
        auto const start = clock::now();
        detail::execute(pl, cf, a, b, c);
        t.push_back(std::chrono::duration<double>(clock::now() - start).count());
    }
    std::sort(t.begin(), t.end());
    return {t[t.size()/2], t.front(), t.back()};
}

int main(int argc, char** argv)
{
    auto const mode   = std::string(argc > 1 ? argv[1] : "count");
    auto const reps   = argc > 2 ? std::atoi(argv[2]) : 7;
    auto const set    = std::string(argc > 3 ? argv[3] : "sdr");
    auto const filter = std::string(argc > 4 ? argv[4] : "");
    auto const cores  = detail::cores;
    auto flush = cache_flush{};
    std::printf("# cores=%u places=%d reps=%d mode=%s flush=%zu MB\n", cores, omp_get_num_places(), reps, mode.c_str(), mode == "cold" ? flush.size >> 20 : st{0});
    std::printf("shape,p,q,case,fused,m,calls,rows,k,n,loop,blas,chunks,median_ms,min_ms,max_ms,gflops,status\n");

    auto measurements = 0ul, pruned = 0ul;
    auto work = 0.0;
    auto const problems = set == "grid" ? grid_problems() : sdr_problems();
    auto current = std::string{};
    auto a = std::unique_ptr<double[]>{};
    for(auto const& pr : problems){
        if(!filter.empty() && pr.name.find(filter) == std::string::npos) continue;
        auto const p    = unsigned(pr.n.size());
        auto const q    = pr.q;
        auto const m    = pr.m;
        auto const pia  = [&]{ auto v = std::vector<st>(p); std::iota(v.begin(), v.end(), st{1}); return v; }();
        auto const wa   = strides(pr.n);
        auto const size = std::accumulate(pr.n.begin(), pr.n.end(), st{1}, std::multiplies<>());
        if((mode == "run" || mode == "cold") && pr.name != current){ a = first_touch(size, 1.0); current = pr.name; }

        auto const nb  = std::vector<st>{m, pr.n[q-1]};
        auto const pib = std::vector<st>{1, 2};
        auto nc = pr.n; nc[q-1] = m;
        auto const wc    = strides(nc);
        auto const csize = std::accumulate(nc.begin(), nc.end(), st{1}, std::multiplies<>());
        auto const b     = (mode == "run" || mode == "cold") ? first_touch(m*pr.n[q-1], 1.0) : nullptr;
        auto const c     = (mode == "run" || mode == "cold") ? first_touch(csize, 0.0) : nullptr;
        auto const flop  = 2.0 * double(size) * double(m);

        auto const qh     = detail::inverse_mode(pia.begin(), pia.end(), q);
        auto const case8  = detail::is_case<8>(p, q, pia.data());
        auto const case67 = detail::is_case<6>(p, q, pia.data()) || detail::is_case<7>(p, q, pia.data());
        auto const max_fused = case8 ? unsigned(qh-1) : 1u;

        for(unsigned fused = 1; fused <= max_fused; ++fused)
        for(unsigned loop = cores; loop >= 1; loop /= 2){
            auto const blas   = cores / loop;
            auto const chunks = case67 ? loop : 1u;
            auto const pl = detail::plan(fused, q, p, pr.n.data(), wa.data(), pia.data(), nb.data(), pib.data(), nc.data(), wc.data(), chunks);
            auto const head = [&]{
                std::printf("%s,%u,%u,%s,%u,%zu,%zu,%zu,%zu,%zu,%u,%u,%u,",
                    pr.name.substr(0, pr.name.find(',')).c_str(), p, q, case8 ? "8" : case67 ? "6/7" : "1-5", case8 ? fused : 0u, m, pl.calls(),
                    case8 ? pl.rows() : 0ul, pr.n[q-1], m, loop, blas, chunks);
            };
            if(loop > 1 && pl.calls() < loop){   // loop threads would idle, logged with the reason
                ++pruned;
                if((mode == "run" || mode == "cold")){ head(); std::printf(",,,,pruned:calls<loop\n"); }
                continue;
            }
            ++measurements;
            work += flop * (reps + 1);
            if(mode == "count") continue;
            auto const cf = detail::config{loop, blas, loop > 1 ? detail::schedule::loop : detail::schedule::sequential};
            auto const t  = mode == "cold" ? time_cold(pl, cf, a.get(), b.get(), c.get(), reps, flush, cores)
                                           : time_of(pl, cf, a.get(), b.get(), c.get(), reps);
            head();
            std::printf("%.4f,%.4f,%.4f,%.2f,measured\n", t.median*1e3, t.min*1e3, t.max*1e3, flop / t.median * 1e-9);
            std::fflush(stdout);
        }
    }
    std::printf("# measurements=%lu pruned=%lu work=%.1f TFLOP\n", measurements, pruned, work*1e-12);
}
