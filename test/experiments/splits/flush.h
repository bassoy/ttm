// Cache flush for cold measurements, shared by splits.cpp and gemm.cpp.
#pragma once
#include <omp.h>
#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <immintrin.h>
#include <initializer_list>
#include <stdexcept>
#include <dirent.h>
#include <fstream>
#include <memory>
#include <set>
#include <string>

using st = std::size_t;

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

// Empties the caches before a timed call. FLUSH picks how:
//   write  every bound thread reads and writes its part of a buffer of twice all L2 and L3 caches (default),
//          which leaves the caches full of dirty lines that the timed call must write back
//   read   the same, but only reads, which leaves clean lines
//   evict  clflushopt on the operands only: they leave every cache, C is written back before the clock starts
//   both   read, then evict
struct cache_flush
{
    struct span { void const* data; st bytes; };

    std::string mode = std::getenv("FLUSH") ? std::getenv("FLUSH") : "write";
    st size = std::max<st>(2*cache_bytes(), st{64} << 20);
    std::unique_ptr<char[]> buffer = std::unique_ptr<char[]>(new char[size]);
    long sink = 0;

    cache_flush()
    {
        if(mode != "write" && mode != "read" && mode != "evict" && mode != "both")
            throw std::invalid_argument("FLUSH must be write, read, evict or both");
        // touch every page once, otherwise reads of untouched pages all hit the kernel's zero page
        auto* const p = buffer.get();
        #pragma omp parallel for schedule(static)
        for(st i = 0; i < size; i += 4096)
            p[i] = 0;
    }

    void operator()(unsigned threads, std::initializer_list<span> operands = {})
    {
        auto* const p = buffer.get();
        auto const n = size;
        if(mode == "write"){
            #pragma omp parallel for schedule(static) num_threads(threads)
            for(st i = 0; i < n; i += 64)
                p[i] = char(p[i] + 1);
        }
        if(mode == "read" || mode == "both"){
            auto sum = 0l;
            #pragma omp parallel for schedule(static) num_threads(threads) reduction(+:sum)
            for(st i = 0; i < n; i += 64)
                sum += p[i];
            sink += sum;
        }
        if(mode == "evict" || mode == "both")
            for(auto const& o : operands)
                evict(threads, static_cast<char const*>(o.data), o.bytes);
    }

    __attribute__((target("clflushopt")))
    static void evict(unsigned threads, char const* p, st bytes)
    {
        auto const first = reinterpret_cast<std::uintptr_t>(p) & ~std::uintptr_t{63};
        auto const end   = reinterpret_cast<std::uintptr_t>(p) + bytes;
        // clflushopt is only ordered by a fence on the thread that issued it
        #pragma omp parallel num_threads(threads)
        {
            #pragma omp for schedule(static)
            for(auto line = first; line < end; line += 64)
                _mm_clflushopt(reinterpret_cast<void*>(line));
            _mm_mfence();
        }
    }
};
