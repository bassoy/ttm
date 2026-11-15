// Prints on which CPU each thread of a split P_loop x P_blas runs, as splits.cpp binds them.
// Usage: where loop blas [loop blas ...], with OMP_PLACES=cores and OMP_PROC_BIND=spread,close from the caller.
#include <omp.h>
#include <sched.h>
#include <cstdio>
#include <cstdlib>
int main(int argc, char** argv)
{
    omp_set_max_active_levels(2);
    for(int i = 1; i + 1 < argc; i += 2){
        int const loop = std::atoi(argv[i]), blas = std::atoi(argv[i+1]);
        int cpu[64][64] = {};
        #pragma omp parallel num_threads(loop)
        {
            int const o = omp_get_thread_num();
            #pragma omp parallel num_threads(blas)
            {
                volatile double x = 0; for(int k = 0; k < 20000000; ++k) x = x + 1;
                cpu[o][omp_get_thread_num()] = sched_getcpu();
            }
        }
        std::printf("%d x %d:", loop, blas);
        for(int o = 0; o < loop; ++o){ std::printf(" ["); for(int b = 0; b < blas; ++b) std::printf("%s%d", b ? "," : "", cpu[o][b]); std::printf("]"); }
        std::printf("\n");
    }
}
