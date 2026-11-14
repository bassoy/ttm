// Cache flush for cold measurements, shared by splits.cpp and gemm.cpp.
#pragma once
#include <omp.h>
#include <algorithm>
#include <cctype>
#include <cstddef>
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

