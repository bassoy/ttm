#!/bin/bash
# Copies a run started by launch.sh into <topic>/results/<host>/<id>/ and reports whether it is done.
#   fetch.sh <host> <id>
set -eu
H=$1; ID=$2
cd "$(dirname "$0")"
D=/usertemp/ti6/ccs6954/iccs27; S=tuhh${H#hpc}
J=$(ssh -n -o BatchMode=yes $S "sed -n 's/^script=//p' $D/runs/$ID/run.txt")
L=${J%%/*}/results/$H/$ID
mkdir -p $L
scp -q -r -o BatchMode=yes "$S:$D/runs/$ID/*" $L/
[ -f $L/done ] && echo "$L: done" || echo "$L: still running"
