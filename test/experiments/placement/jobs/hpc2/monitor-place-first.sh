#!/bin/bash
# Record of a run before launch.sh: fixed paths and an uncommitted copy of the checkout, partly in the old layout.
# Where the files it names lie now: test/experiments/README.md, section "Old job scripts".
# Logs every 20 s who is logged in, the load, the CPU use of other users and the progress of the run.
me=$(whoami)
D=/usertemp/ti6/ccs6954/iccs27
log=$D/monitor-place-first.log
echo "time,load1,users,others_cpu_percent,top_other,rows" > $log
while [ ! -f $D/run-place.done ]; do sleep 30; done
while [ ! -f $D/run-place-first.done ]; do
  users=$(who | awk '{print $1}' | sort -u | tr '\n' ' ')
  others=$(ps -eo user:20,pcpu --no-headers | awk -v me=$me '$1!=me {s+=$2} END{printf "%.0f", s}')
  top=$(ps -eo user:20,pcpu,comm --no-headers --sort=-pcpu | awk -v me=$me '$1!=me {print $1"/"$3"/"$2; exit}')
  rows=$(wc -l < $D/splits-hpc2-32-v4a-place-first.csv 2>/dev/null)
  echo "$(date +%T),$(cut -d' ' -f1 /proc/loadavg),$users,$others,$top,$rows" >> $log
  sleep 20
done
