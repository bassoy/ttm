// Experiment: do splits P_loop x P_blas inside the corners beat par-loop (P x 1) and par-blas (1 x P)?
// Runs ttm through plan and execute, every number of fused modes in case 8, chunks = P_loop in cases 6
// and 7, and every power-of-two split of the cores. Prints one CSV line per configuration.
// Two sets of shapes:
//   sdr   SDRBench, TuckerMPI and synthetic shapes near their original sizes, every mode q, ranks of 10 and 25 %
//   grid  constructed shapes (a, b, K, L2) with q = 3: one fused mode gives b*L2 gemm calls of a x K x m,
//         two fused modes give L2 calls of (a*b) x K x m. The grid spans a, b, K, m and L2.
//   file  any path ending in .csv: problems from cover.py (name,extents,q,m), e.g. the dense grid v2 or the covering set v3
// Problems below 2 GFLOP also run with fewer threads T = P/2, P/4, ..., 1, every split of T, placed spread over
// all cores and, unless PLACE=spread, compact on the first T cores.
// Usage: splits count|run|cold [reps] [sdr|grid|file.csv] [shape filter], OMP_PLACES and OMP_PROC_BIND come from the caller.
//   count  prints the number of measurements and the total work without running them
//   run    measures warm: repeated calls on the same data, short calls in batches of at least 5 ms
//   cold   flushes the caches of all cores before every timed call, which then runs alone; FLUSH picks how (flush.h)
// DATA=first places the tensors on the node of the main thread instead of on every node.
#include <tlib/ttm.h>
#include "../flush/flush.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <dirent.h>
#include <fstream>
#include <memory>
#include <set>
#include <sstream>
#include <numeric>
#include <stdexcept>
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

// pi is the layout of A and C (empty: first-order), b_row selects a row-major B.
struct problem { std::string name; std::vector<st> n; unsigned q; st m; std::vector<st> pi = {}; bool b_row = false; };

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

// Problems listed by cover.py: name,extents,q,m and optionally layout,b with x-separated extents and layout.
static std::vector<problem> file_problems(std::string const& path)
{
    auto ps = std::vector<problem>{};
    auto in = std::ifstream(path);
    auto line = std::string{};
    std::getline(in, line);                                  // header
    while(std::getline(in, line)){
        auto fields = std::vector<std::string>{};
        auto ss = std::istringstream(line);
        for(auto f = std::string{}; std::getline(ss, f, ',');) fields.push_back(f);
        if(fields.size() != 4 && fields.size() != 6) continue;
        auto const split = [](std::string const& text){
            auto v = std::vector<st>{};
            auto es = std::istringstream(text);
            for(auto e = std::string{}; std::getline(es, e, 'x');) v.push_back(std::stoul(e));
            return v;
        };
        auto pr = problem{fields[0] + ",", split(fields[1]), unsigned(std::stoul(fields[2])), std::stoul(fields[3])};
        if(fields.size() == 6){ pr.pi = split(fields[4]); pr.b_row = fields[5] == "rm"; }
        ps.push_back(pr);
    }
    return ps;
}

// Strides of a tensor with layout pi: the mode pi[0] is contiguous, pi[p-1] has the largest stride.
static std::vector<st> strides(std::vector<st> const& n, std::vector<st> const& pi)
{
    auto w = std::vector<st>(n.size(), 1);
    for(st r = 1; r < n.size(); ++r) w[pi[r]-1] = w[pi[r-1]-1]*n[pi[r-1]-1];
    return w;
}

// Allocates n values and touches them in parallel, so the pages land on the NUMA node of the bound threads.
// DATA picks the NUMA node of the tensors: spread (default) touches them with all cores, so their pages lie
// on every node; first touches them with the main thread, so they lie on its node as after a serial start.
static std::string const data = [] {
    auto const d = std::string(std::getenv("DATA") ? std::getenv("DATA") : "spread");
    if(d != "spread" && d != "first") throw std::invalid_argument("DATA must be spread or first");
    return d;
}();

static std::unique_ptr<double[]> first_touch(st n, double value)
{
    auto v = std::unique_ptr<double[]>(new double[n]);
    #pragma omp parallel for schedule(static) if(data == "spread")
    for(st i = 0; i < n; ++i) v[i] = value;
    return v;
}

struct timing { double median, min, max; int reps; };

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
    return {t[t.size()/2], t.front(), t.back(), reps};
}

// Flushes the caches before one warm-up and before each timed call. Runs at least reps calls and,
// for short calls, more until 0.2 s are measured, at most 50: short calls scatter most.
// WARM=1 runs a tiny ttm with the same configuration on its own data after each flush, so the thread
// teams of the configuration are ready again while the operands stay cold.
// PLACE picks the placements of fewer threads than cores: both (default) measures spread and compact,
// spread only spread.
static bool const compact_too = [] {
    auto const pl = std::string(std::getenv("PLACE") ? std::getenv("PLACE") : "both");
    if(pl != "both" && pl != "spread") throw std::invalid_argument("PLACE must be both or spread");
    return pl == "both";
}();

// TMIN=t runs every problem, whatever its work, with T = P, P/2, ..., t threads.
static unsigned const tmin = std::getenv("TMIN") ? unsigned(std::atoi(std::getenv("TMIN"))) : 0u;

static bool const warm_teams = std::getenv("WARM") && std::string(std::getenv("WARM")) == "1";

static timing time_cold(detail::plan const& pl, detail::config const& cf, double const* a, double const* b, double* c,
                        st asize, st bsize, st csize, int reps, cache_flush& flush, unsigned cores)
{
    using clock = std::chrono::steady_clock;
    // the tiny ttm: q = 2, one fused mode, loop_threads calls of an 8 x 2 x 2 gemm
    auto const dn = std::vector<st>{8, 2, std::max<st>(cf.loop_threads, 1)}, dpi = std::vector<st>{1, 2, 3};
    auto const dnb = std::vector<st>{2, 2}, dpib = std::vector<st>{1, 2};
    auto const dw = detail::generate_strides(dn, dpi);
    auto const dsize = 16*dn[2];
    auto da = std::vector<double>(dsize, 1.0), db = std::vector<double>(4, 1.0), dc = std::vector<double>(dsize);
    auto const dpl = detail::plan(1u, 2u, 3u, dn.data(), dw.data(), dpi.data(), dnb.data(), dpib.data(), dn.data(), dw.data());
    auto const flush_all = [&]{
        flush(cores, {{a, asize*sizeof(double)}, {b, bsize*sizeof(double)}, {c, csize*sizeof(double)}});
        if(warm_teams) detail::execute(dpl, cf, da.data(), db.data(), dc.data());
    };
    flush_all();
    detail::execute(pl, cf, a, b, c);
    auto t = std::vector<double>{};
    auto total = 0.0;
    while(int(t.size()) < reps || (total < 0.2 && t.size() < 50)){
        flush_all();
        auto const start = clock::now();
        detail::execute(pl, cf, a, b, c);
        t.push_back(std::chrono::duration<double>(clock::now() - start).count());
        total += t.back();
    }
    std::sort(t.begin(), t.end());
    return {t[t.size()/2], t.front(), t.back(), int(t.size())};
}

int main(int argc, char** argv)
{
    auto const mode   = std::string(argc > 1 ? argv[1] : "count");
    auto const reps   = argc > 2 ? std::atoi(argv[2]) : 7;
    auto const set    = std::string(argc > 3 ? argv[3] : "sdr");
    auto const filter = std::string(argc > 4 ? argv[4] : "");
    auto const cores  = detail::cores;
    auto flush = cache_flush{};
    std::printf("# cores=%u places=%d reps=%d mode=%s flush=%s %zu MB data=%s warm=%d tmin=%u compact=%d\n", cores, omp_get_num_places(), reps, mode.c_str(), flush.mode.c_str(), mode == "cold" ? flush.size >> 20 : st{0}, data.c_str(), int(warm_teams), tmin, int(compact_too));
    std::printf("shape,p,q,case,fused,m,calls,rows,k,n,loop,blas,chunks,place,median_ms,min_ms,max_ms,gflops,reps,status\n");

    auto measurements = 0ul, pruned = 0ul;
    auto work = 0.0;
    auto const problems = set == "grid" ? grid_problems()
                        : set.size() > 4 && set.substr(set.size()-4) == ".csv" ? file_problems(set)
                        : sdr_problems();
    auto current = std::string{};
    auto a = std::unique_ptr<double[]>{};
    for(auto const& pr : problems){
        if(!filter.empty() && pr.name.find(filter) == std::string::npos) continue;
        auto const p    = unsigned(pr.n.size());
        auto const q    = pr.q;
        auto const m    = pr.m;
        auto const pia  = !pr.pi.empty() ? pr.pi : [&]{ auto v = std::vector<st>(p); std::iota(v.begin(), v.end(), st{1}); return v; }();
        auto const wa   = strides(pr.n, pia);
        auto const size = std::accumulate(pr.n.begin(), pr.n.end(), st{1}, std::multiplies<>());
        if((mode == "run" || mode == "cold") && pr.name != current){ a = first_touch(size, 1.0); current = pr.name; }

        auto const nb  = std::vector<st>{m, pr.n[q-1]};
        auto const pib = pr.b_row ? std::vector<st>{2, 1} : std::vector<st>{1, 2};
        auto nc = pr.n; nc[q-1] = m;
        auto const wc    = strides(nc, pia);
        auto const csize = std::accumulate(nc.begin(), nc.end(), st{1}, std::multiplies<>());
        auto const b     = (mode == "run" || mode == "cold") ? first_touch(m*pr.n[q-1], 1.0) : nullptr;
        auto const c     = (mode == "run" || mode == "cold") ? first_touch(csize, 0.0) : nullptr;
        auto const flop  = 2.0 * double(size) * double(m);

        auto const qh     = detail::inverse_mode(pia.begin(), pia.end(), q);
        auto const case8  = detail::is_case<8>(p, q, pia.data());
        auto const case67 = detail::is_case<6>(p, q, pia.data()) || detail::is_case<7>(p, q, pia.data());
        auto const max_fused = case8 ? unsigned(qh-1) : 1u;

        auto const small  = flop < 2e9;                      // below 2 GFLOP also fewer threads
        auto const lowest = tmin > 0 ? tmin : small ? 1u : cores;
        for(unsigned fused = 1; fused <= max_fused; ++fused)
        for(unsigned threads = cores; threads >= lowest; threads /= 2)
        for(unsigned loop = threads; loop >= 1; loop /= 2){
            auto const blas   = threads / loop;
            auto const chunks = case67 ? loop : 1u;
            if(case67 && chunks > size / pr.n[q-1]){             // more chunks than rows or columns, logged with the reason
                ++pruned;
                if(mode != "count")
                    std::printf("%s,%u,%u,6/7,0,%zu,0,0,%zu,%zu,%u,%u,%u,,,,,,,pruned:chunks>nn\n",
                        pr.name.substr(0, pr.name.find(',')).c_str(), p, q, m, pr.n[q-1], m, loop, blas, chunks);
                continue;
            }
            auto const pl = detail::plan(fused, q, p, pr.n.data(), wa.data(), pia.data(), nb.data(), pib.data(), nc.data(), wc.data(), chunks);
            auto const head = [&](char const* place){
                std::printf("%s,%u,%u,%s,%u,%zu,%zu,%zu,%zu,%zu,%u,%u,%u,%s,",
                    pr.name.substr(0, pr.name.find(',')).c_str(), p, q, case8 ? "8" : case67 ? "6/7" : "1-5", case8 ? fused : 0u, m, pl.calls(),
                    case8 ? pl.rows() : 0ul, pr.n[q-1], m, loop, blas, chunks, place);
            };
            if(loop > 1 && pl.calls() < loop){   // loop threads would idle, logged with the reason
                ++pruned;
                if((mode == "run" || mode == "cold")){ head(""); std::printf(",,,,,pruned:calls<loop\n"); }
                continue;
            }
            for(auto place : {detail::placement::spread, detail::placement::compact}){
                if(place == detail::placement::compact && (threads == cores || threads == 1u || !compact_too)) continue;   // nothing to place
                ++measurements;
                work += flop * (reps + 1);
                if(mode == "count") continue;
                auto const cf = detail::config{loop, blas, loop > 1 ? detail::schedule::loop : detail::schedule::sequential, true, place};
                auto const t  = mode == "cold" ? time_cold(pl, cf, a.get(), b.get(), c.get(), size, m*pr.n[q-1], csize, reps, flush, cores)
                                               : time_of(pl, cf, a.get(), b.get(), c.get(), reps);
                head(place == detail::placement::spread ? "spread" : "compact");
                std::printf("%.4f,%.4f,%.4f,%.2f,%d,measured\n", t.median*1e3, t.min*1e3, t.max*1e3, flop / t.median * 1e-9, t.reps);
                std::fflush(stdout);
            }
        }
    }
    std::printf("# measurements=%lu pruned=%lu work=%.1f TFLOP\n", measurements, pruned, work*1e-12);
}
