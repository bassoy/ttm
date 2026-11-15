#!/bin/bash -l

# EPYC 9354 (2 x 32 cores), whole node: the team-cost probe, STREAM, the gemm surface and throughput,
# then the structured set s, cold with warm teams (WARM=1), spread placement only (PLACE=spread).
# Everything runs in the tensor image under rootless podman with a node-local image store.
# cpus 0-63 are the first hardware thread of each core, so one thread per core as with 0-31 on hpc2.
# The script travels with the sources; ~/slurm/iccs27/epyc9354/splits.sh is a symbolic link to it:
#   sbatch ~/slurm/iccs27/epyc9354/splits.sh
# A short check (image load, affinity, team probe):
#   sbatch --time=0:15:00 --export=ALL,STEPS=check ~/slurm/iccs27/epyc9354/splits.sh

#SBATCH --job-name=tlib-epyc-splits
#SBATCH --output=/work/ti6/ccs6954/iccs27/slurm/%j_epyc_splits.out
#SBATCH --error=/work/ti6/ccs6954/iccs27/slurm/%j_epyc_splits.err
#SBATCH --ntasks=1
#SBATCH --constraint="rack27|rack26|rack25|rack15|rack16"
#SBATCH --time=48:00:00
#SBATCH --exclusive
#SBATCH --mail-user=cem.bassoy@tuhh.de

set -u
# $WORK (shared, kept 2 months) holds the inputs, $PERM (shared, snapshots) the results,
# $SCRATCH (the node's own SSD, gone at reboot) the podman store
D=$WORK/iccs27
T=$D/ttm-s                                   # sources, a git archive of the ttm checkout
IMAGE=$D/tensor-26.04-aocl.tar.zst
O=$PERM/iccs27/epyc9354-$SLURM_JOBID         # all results of this job
CPUS=0-63
STEPS=${STEPS:-all}                          # all or check
mkdir -p $O
log() { echo "$(date +%F' '%T) $*" >> $O/steps.log; }

# the machine as the job sees it
{
  hostname; lscpu; numactl -H 2>/dev/null
  echo "thp: $(cat /sys/kernel/mm/transparent_hugepage/enabled)"
  echo "numa_balancing: $(cat /proc/sys/kernel/numa_balancing)"
  echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)"
  echo "affinity: $(taskset -cp $$)"
  echo "sources: $(cat $T/COMMIT 2>/dev/null)"
} > $O/machine.txt 2>&1

# node-local image store, rootless podman does not work on a network file system
S=$SCRATCH/podman-$SLURM_JOBID
mkdir -p $S/root $S/run
P="podman --root $S/root --runroot $S/run --storage-driver vfs --storage-opt vfs.ignore_chown_errors=true"
R="$P run --rm --init --network=none --cgroups=disabled --security-opt label=disable -e RUNTIME=libomp -v $T:/ttm:ro"
I=tensor:26.04-aocl
trap 'rm -rf $S' EXIT

log "load image"
$P load -i $IMAGE > $O/podman-load.log 2>&1 || { log "podman load failed"; exit 1; }
$R $I bash -c "nproc; taskset -cp \$\$" > $O/container-affinity.txt 2>&1 || { log "podman run failed"; exit 1; }

log "teams"
$R $I bash /ttm/test/experiments/teams/run.sh $CPUS > $O/teams.csv 2> $O/teams.err
[ "$STEPS" = check ] && { log "done"; exit; }
log "stream"
$R $I bash /ttm/test/experiments/stream/run.sh $CPUS 27 10 > $O/stream.csv 2> $O/stream.err
log "gemm throughput"
$R $I bash /ttm/test/experiments/gemm/run.sh $CPUS throughput 5 > $O/gemm-throughput.csv 2> $O/gemm-throughput.err
log "gemm surface"
$R $I bash /ttm/test/experiments/gemm/run.sh $CPUS cold 5 > $O/gemm-surface.csv 2> $O/gemm-surface.err
log "s"
$R -e WARM=1 -e PLACE=spread $I bash /ttm/test/experiments/splits/run.sh $CPUS cold 10 /ttm/test/experiments/splits/sets/s.csv > $O/splits-s.csv 2> $O/splits-s.err
log "done"

exit
