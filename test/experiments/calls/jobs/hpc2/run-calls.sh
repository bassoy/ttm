#!/bin/bash
# hpc2: the cost per BLAS call of 1 x T. Runs calls.cpp with cpus 0-31 and 0-63, OMP_PROC_BIND spread,close
# (as splits.cpp) and close (as gemm.cpp), and KMP_BLOCKTIME at the default of 200 ms, 0 and infinite.
# A monitor in the background logs every 20 s the load and the CPU use of other users.
# Start it from the ttm checkout with test/experiments/launch.sh hpc2 calls/jobs/hpc2/run-calls.sh, which sets T (sources) and O (run folder).
# Output in $O: one CSV per variant, steps.log, monitor.log and done at the end.
T=${T:?set by launch.sh}; O=${O:?set by launch.sh}
P="nice -n 10 podman --storage-opt vfs.ignore_chown_errors=true run --rm --init --network=none --security-opt label=disable -v $T:/ttm:ro"
I=tensor:26.04-aocl
me=$(whoami)
monitor() {
  echo "time,load1,users,others_cpu_percent,top_other,step" > $O/monitor.log
  while [ ! -f $O/done ]; do
    users=$(who | awk '{print $1}' | sort -u | tr '\n' ' ')
    others=$(ps -eo user:20,pcpu --no-headers | awk -v me=$me '$1!=me {s+=$2} END{printf "%.0f", s}')
    top=$(ps -eo user:20,pcpu,comm --no-headers --sort=-pcpu | awk -v me=$me '$1!=me {print $1"/"$3"/"$2; exit}')
    echo "$(date +%T),$(cut -d' ' -f1 /proc/loadavg),$users,$others,$top,$(tail -1 $O/steps.log 2>/dev/null)" >> $O/monitor.log
    sleep 20
  done
}
log() { echo "$(date +%T) $*" >> $O/steps.log; }
monitor &
log "start $(cat $T/COMMIT)"
for c in 0-31 0-63; do
  for b in spread,close close; do
    for bt in default 0 infinite; do
      name=calls-$c-${b%%,*}-bt$bt
      [ $bt = default ] && e="" || e="-e KMP_BLOCKTIME=$bt"
      $P -e BIND=$b $e $I bash /ttm/test/experiments/calls/run.sh $c 1000 7 > $O/$name.csv 2> $O/$name.err
      log "$name rc=$?"
    done
  done
done
echo done > $O/done
wait
