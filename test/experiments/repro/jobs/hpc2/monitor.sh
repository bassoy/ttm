#!/bin/bash
# Record of a run before launch.sh: fixed paths and an uncommitted copy of the checkout, partly in the old layout.
# Where the files it names lie now: test/experiments/README.md, section "Old job scripts".
# Logs every 20 s who is logged in, the load, the CPU use of other users and the progress of both socket runs.
me=$(whoami)
log=/usertemp/ti6/ccs6954/iccs27/monitor-v4a.log
echo "time,load1,users,others_cpu_percent,top_other,rows_s0,rows_s1" > $log
while [ ! -f /usertemp/ti6/ccs6954/iccs27/run-v4a-s0.done -o ! -f /usertemp/ti6/ccs6954/iccs27/run-v4a-s1.done ]; do
  users=$(who | awk '{print $1}' | sort -u | tr '\n' ' ')
  others=$(ps -eo user:20,pcpu --no-headers | awk -v me=$me '$1!=me {s+=$2} END{printf "%.0f", s}')
  top=$(ps -eo user:20,pcpu,comm --no-headers --sort=-pcpu | awk -v me=$me '$1!=me {print $1"/"$3"/"$2; exit}')
  r0=$(wc -l < /usertemp/ti6/ccs6954/iccs27/splits-hpc2-s0-16-v4a-cold.csv 2>/dev/null)
  r1=$(wc -l < /usertemp/ti6/ccs6954/iccs27/splits-hpc2-s1-16-v4a-cold.csv 2>/dev/null)
  echo "$(date +%T),$(cut -d' ' -f1 /proc/loadavg),$users,$others,$top,$r0,$r1" >> $log
  sleep 20
done
