// AOCL: what does bli_thread_get_num_threads return inside a region after a set?
#include <omp.h>
#include <blis.h>
#include <cstdio>
#include <initializer_list>
int main()
{
    std::printf("main initial %d\n", int(bli_thread_get_num_threads()));
    for(int v : {1, 2, 3, 1}){
        int got[2], got2[2];
        #pragma omp parallel num_threads(2)
        {
            int id = omp_get_thread_num();
            bli_thread_set_num_threads(v);
            got[id] = int(bli_thread_get_num_threads());
            #pragma omp barrier
            got2[id] = int(bli_thread_get_num_threads());
        }
        std::printf("levels=%d set %d: right after t0=%d t1=%d | after barrier t0=%d t1=%d | main after=%d\n",
            omp_get_max_active_levels(), v, got[0], got[1], got2[0], got2[1], int(bli_thread_get_num_threads()));
    }
    bli_thread_set_ways(1,1,2,1,1);
    std::printf("main after set_ways: %d\n", int(bli_thread_get_num_threads()));
}
