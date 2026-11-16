# Sourced by job scripts: monitor & logs every 20 s into $O/monitor.log who is logged in, the load,
# the CPU use of other users, their busiest process and the last line of $O/steps.log, until $O/done exists.
monitor() {
  local me=$(whoami)
  echo "time,load1,users,others_cpu_percent,top_other,step" > $O/monitor.log
  while [ ! -f $O/done ]; do
    local users=$(who | awk '{print $1}' | sort -u | tr '\n' ' ')
    local others=$(ps -eo user:20,pcpu --no-headers | awk -v me=$me '$1!=me {s+=$2} END{printf "%.0f", s}')
    local top=$(ps -eo user:20,pcpu,comm --no-headers --sort=-pcpu | awk -v me=$me '$1!=me {print $1"/"$3"/"$2; exit}')
    echo "$(date +%T),$(cut -d' ' -f1 /proc/loadavg),$users,$others,$top,$(tail -1 $O/steps.log 2>/dev/null)" >> $O/monitor.log
    sleep 20
  done
}
log() { echo "$(date +%T) $*" >> $O/steps.log; }
