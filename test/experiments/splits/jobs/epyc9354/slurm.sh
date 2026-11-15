#!/bin/bash -l

# EPYC 9354 (2 x 32 cores), whole node: the team-cost probe, STREAM, the gemm surface and throughput,
# then the structured set s, cold with warm teams (WARM=1), spread placement only (PLACE=spread).
# Everything runs in the tensor image under rootless podman with a node-local image store.
# cpus 0-63 are the first hardware thread of each core, so one thread per core as with 0-31 on hpc2.
# The script travels with the sources; ~/slurm/iccs27/epyc9354/splits.sh is a symbolic link to it:
#   sbatch ~/slurm/iccs27/epyc9354/splits.sh
# A short check (image load, affinity, team probe, count of s):
#   sbatch --time=0:15:00 --export=ALL,STEPS=check ~/slurm/iccs27/epyc9354/splits.sh
# Slurm copies this script at submit time but reads ttm-s at run time: leave ttm-s alone while the job waits.

#SBATCH --job-name=tlib-epyc-splits
#SBATCH --output=/work/ti6/ccs6954/iccs27/slurm/%j_epyc_splits.out
#SBATCH --error=/work/ti6/ccs6954/iccs27/slurm/%j_epyc_splits.err
#SBATCH --ntasks=1
#SBATCH --constraint="(rack27|rack26|rack25|rack15|rack16)&OS9"
#SBATCH --time=48:00:00
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=cem.bassoy@tuhh.de

set -u
# $WORK (shared, kept 2 months) holds the inputs and the results, $SCRATCH (the node's own SSD, gone at
# reboot) the podman store. $PERM is read-only on compute nodes: copy the results there from a login node.
D=$WORK/iccs27
T=$D/ttm-s                                   # sources, a git archive of the ttm checkout
IMAGE=$D/tensor-26.04-aocl.tar.zst
O=$D/epyc9354-$SLURM_JOBID                   # all results of this job
CPUS=0-63
STEPS=${STEPS:-all}                          # all or check
case $STEPS in all|check) ;; *) echo "STEPS must be all or check, not $STEPS" >&2; exit 1 ;; esac
mkdir -p $O || { echo "cannot create $O" >&2; exit 1; }
log() { echo "$(date +%F' '%T) $*" >> $O/steps.log; }
failed=0
# step name command...: runs one step and logs its exit code; a failed step does not stop the job
step() { local name=$1; shift; log "$name"; "$@"; local rc=$?; log "$name rc=$rc"; [ $rc = 0 ] || failed=1; }

[ -s $T/COMMIT ] || { log "no COMMIT in $T"; exit 1; }
cp "$0" $O/slurm.sh

# the machine as the job sees it
{
  hostname; uname -r; lscpu; numactl -H 2>/dev/null
  echo "thp: $(cat /sys/kernel/mm/transparent_hugepage/enabled)"
  echo "numa_balancing: $(cat /proc/sys/kernel/numa_balancing)"
  echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)"
  echo "affinity: $(taskset -cp $$)"
  echo "sources: $(cat $T/COMMIT)"
  echo "s.csv: $(sha256sum $T/test/experiments/splits/sets/s.csv)"
  env | grep ^SLURM
} > $O/machine.txt 2>&1
lscpu | grep -q 'EPYC 9354' || { log "not an EPYC 9354 node"; exit 1; }

# node-local image store, rootless podman does not work on a network file system;
# XDG_RUNTIME_DIR and TMPDIR come from the login node and may not exist here
S=$SCRATCH/podman-$SLURM_JOBID
mkdir -p $S/root $S/run $S/tmp && mkdir -p -m 700 $S/xdg
export XDG_RUNTIME_DIR=$S/xdg TMPDIR=$S/tmp
# the image layers keep read-only directories, so give them write permission before removing the store
trap 'chmod -R u+rwx $S 2>/dev/null; rm -rf $S' EXIT
P="podman --root $S/root --runroot $S/run --storage-driver vfs --storage-opt vfs.ignore_chown_errors=true"
$P version >> $O/machine.txt 2>&1
# crun with --cgroups=disabled keeps the container in the cgroup of the job; the host name goes into the CSV headers
R="$P run --rm --init --pull=never --network=none --runtime crun --cgroups=disabled --hostname $(hostname -s) --security-opt label=disable -e RUNTIME=libomp -v $T:/ttm:ro"
I=tensor:26.04-aocl

log "load image"
$P load -i $IMAGE > $O/podman-load.log 2>&1 || { log "podman load failed"; exit 1; }
$R $I bash -c "nproc; taskset -cp \$\$" > $O/container-affinity.txt 2>&1 || { log "podman run failed"; exit 1; }

step teams $R $I bash /ttm/test/experiments/teams/run.sh $CPUS > $O/teams.csv 2> $O/teams.err
grep -q 'cores=64 places=64' $O/teams.csv || { log "wrong cpu set, see teams.csv"; exit 1; }
if [ "$STEPS" = check ]; then
  step "count s" $R -e WARM=1 -e PLACE=spread $I bash /ttm/test/experiments/splits/run.sh $CPUS count 10 /ttm/test/experiments/splits/sets/s.csv > $O/splits-s-count.csv 2> $O/splits-s-count.err
  grep -q 'measurements=115788' $O/splits-s-count.csv || { log "count of s is not 115788"; failed=1; }
else
  step stream $R $I bash /ttm/test/experiments/stream/run.sh $CPUS 27 10 > $O/stream.csv 2> $O/stream.err
  step "gemm throughput" $R $I bash /ttm/test/experiments/gemm/run.sh $CPUS throughput 5 > $O/gemm-throughput.csv 2> $O/gemm-throughput.err
  step "gemm surface" $R $I bash /ttm/test/experiments/gemm/run.sh $CPUS cold 5 > $O/gemm-surface.csv 2> $O/gemm-surface.err
  step s $R -e WARM=1 -e PLACE=spread $I bash /ttm/test/experiments/splits/run.sh $CPUS cold 10 /ttm/test/experiments/splits/sets/s.csv > $O/splits-s.csv 2> $O/splits-s.err
fi
log "done failed=$failed"
exit $failed
