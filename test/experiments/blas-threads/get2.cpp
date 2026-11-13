// same as get.cpp, but through the helpers of ttm.h and with parallel for as in ttm.h:764
#include <tlib/detail/ttm.h>
#include <cstdio>
using namespace tlib::ttm::detail;
int main()
{
    long got[8] = {};
    #pragma omp parallel for schedule(static) num_threads(cores) proc_bind(spread)
    for(int k = 0; k < 4; ++k){
        set_blas_threads_min();
        got[k] = long(get_blas_threads());
    }
    std::printf("cores=%u levels=%d: %ld %ld %ld %ld\n", cores, omp_get_max_active_levels(), got[0], got[1], got[2], got[3]);
    #pragma omp parallel num_threads(2)
    {
        bli_thread_set_num_threads(1);
        long v = bli_thread_get_num_threads();
        #pragma omp critical
        std::printf("  raw dim_t get in region: %ld\n", v);
    }
}
