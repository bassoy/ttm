// Which places and binding does the OpenMP runtime use without OMP_PLACES and OMP_PROC_BIND?
#include <omp.h>
#include <sched.h>
#include <cstdio>
int main()
{
    std::printf("proc_bind default: %d (0 false, 1 true, 2 primary, 3 close, 4 spread)\n", int(omp_get_proc_bind()));
    std::printf("places: %d\n", omp_get_num_places());
    for(int i = 0; i < omp_get_num_places(); ++i){
        int ids[64]; omp_get_place_proc_ids(i, ids);
        std::printf("  place %d:", i);
        for(int k = 0; k < omp_get_place_num_procs(i); ++k) std::printf(" %d", ids[k]);
        std::printf("\n");
    }
    #pragma omp parallel num_threads(2) proc_bind(spread)
    {
        #pragma omp critical
        std::printf("  spread: thread %d on place %d, cpu %d\n", omp_get_thread_num(), omp_get_place_num(), sched_getcpu());
    }
}
