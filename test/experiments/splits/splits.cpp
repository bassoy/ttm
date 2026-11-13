// Experiment: do splits P_loop x P_blas inside the corners beat par-loop (P x 1) and par-blas (1 x P)?
// Runs ttm through plan and execute on scaled-down SDRBench shapes, every mode q, rank m = n_q/10,
// slices and the largest subtensors in case 8, chunks = P_loop in cases 6 and 7.
// Usage: splits [reps] [shapes], shapes limits the number of shapes, OMP_PLACES and OMP_PROC_BIND come from the caller.
#include <tlib/ttm.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>

using namespace tlib::ttm;
using st = std::size_t;

struct shape { const char* name; std::vector<st> n; };

// Scaled-down SDRBench shapes that fit a few hundred MB per tensor.
static const std::vector<shape> shapes = {
    {"hurricane/2", {100, 250, 250, 13}},
    {"nyx/2",       {256, 256, 256, 6}},
    {"qmcpack/4",   {69, 69, 115, 72}},
    {"s3d-tucker/2",{250, 250, 13, 11, 4}},
};

static std::vector<st> strides(std::vector<st> const& n)
{
    auto w = std::vector<st>(n.size(), 1);
    for(st r = 1; r < n.size(); ++r) w[r] = w[r-1]*n[r-1];
    return w;
}

// Returns the median time of reps runs in seconds after one warm-up run.
static double time_of(detail::plan const& pl, detail::config const& cf, double const* a, double const* b, double* c, int reps)
{
    detail::execute(pl, cf, a, b, c);
    auto t = std::vector<double>{};
    for(int r = 0; r < reps; ++r){
        auto const start = std::chrono::steady_clock::now();
        detail::execute(pl, cf, a, b, c);
        t.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    }
    std::nth_element(t.begin(), t.begin()+t.size()/2, t.end());
    return t[t.size()/2];
}

int main(int argc, char** argv)
{
    auto const reps  = argc > 1 ? std::atoi(argv[1]) : 3;
    auto const count = argc > 2 ? std::size_t(std::atoi(argv[2])) : shapes.size();
    auto const cores = detail::cores;
    std::printf("cores=%u places=%d\n", cores, omp_get_num_places());
    std::printf("%-13s %2s %4s %5s %9s %20s %8s %10s %8s %s\n", "shape", "q", "case", "fused", "calls", "gemm M x K x N", "split", "time[ms]", "GFLOP/s", "");

    for(auto const& sh : std::vector<shape>(shapes.begin(), shapes.begin()+std::min(count, shapes.size()))){
        auto const p   = unsigned(sh.n.size());
        auto const pia = [&]{ auto v = std::vector<st>(p); std::iota(v.begin(), v.end(), st{1}); return v; }();
        auto const wa  = strides(sh.n);
        auto const a   = std::vector<double>(std::accumulate(sh.n.begin(), sh.n.end(), st{1}, std::multiplies<>()), 1.0);

        for(unsigned q = 1; q <= p; ++q){
            auto const m  = std::max<st>(1, sh.n[q-1]/10);
            auto const nb = std::vector<st>{m, sh.n[q-1]};
            auto const pib = std::vector<st>{1, 2};
            auto nc = sh.n; nc[q-1] = m;
            auto const wc = strides(nc);
            auto const b  = std::vector<double>(m*sh.n[q-1], 1.0);
            auto c        = std::vector<double>(std::accumulate(nc.begin(), nc.end(), st{1}, std::multiplies<>()));
            auto const flop = 2.0 * double(a.size()) * double(m);

            auto const case8  = detail::is_case<8>(p, q, pia.data());
            auto const case67 = detail::is_case<6>(p, q, pia.data()) || detail::is_case<7>(p, q, pia.data());
            auto const fused_list = case8 ? std::vector<unsigned>{detail::plan::slices, detail::plan::subtensors} : std::vector<unsigned>{1u};

            for(auto fused : fused_list){
                if(case8 && fused == detail::plan::subtensors && q == 2) continue;   // the largest subtensor equals the slice
                auto best = 0.0; auto best_split = std::string{};
                for(unsigned loop = cores; loop >= 1; loop /= 2){
                    auto const blas   = cores / loop;
                    auto const chunks = case67 ? loop : 1u;
                    auto const pl = detail::plan(fused, q, p, sh.n.data(), wa.data(), pia.data(), nb.data(), pib.data(), nc.data(), wc.data(), chunks);
                    if(loop > 1 && pl.calls() < loop) continue;   // empty loop threads
                    auto const cf = detail::config{loop, blas, loop > 1 ? detail::schedule::loop : detail::schedule::sequential};
                    auto const t  = time_of(pl, cf, a.data(), b.data(), c.data(), reps);
                    auto const gf = flop / t * 1e-9;
                    auto const split = std::to_string(loop) + "x" + std::to_string(blas);
                    if(gf > best){ best = gf; best_split = split; }
                    std::printf("%-13s %2u %4s %5s %9zu %20s %8s %10.3f %8.1f\n", sh.name, q,
                        case8 ? "8" : case67 ? "6/7" : "1-5", case8 ? (fused == 1u ? "slice" : "max") : "-",
                        pl.calls(), (case8 ? std::to_string(pl.rows()) + "x" + std::to_string(sh.n[q-1]) + "x" + std::to_string(m) : std::string("-")).c_str(),
                        split.c_str(), t*1e3, gf);
                }
                std::printf("%-13s %2u best %s %.1f GFLOP/s\n", sh.name, q, best_split.c_str(), best);
            }
        }
    }
}
