#!/bin/bash
# Starts a job script of an experiment on a login node so that the run can be repeated.
#   launch.sh <host> <topic>/jobs/<host>/<script>.sh [revision]
# The revision (default HEAD) goes as a git archive to $D/src/ttm-<commit> on the host, once per commit.
# Each run gets its own folder $D/runs/<id>, id = <date>-<time>-<script>, with
#   run.txt  revision, commit, host, start, image and the command that repeats the run
#   job.sh   the job script exactly as it ran
#   job.out  its output; the job writes its results, steps.log and at the end done into the same folder
# The job script gets T (the sources) and O (the run folder) from the environment.
# fetch.sh copies a finished run into <topic>/results/<host>/<id>/.
set -eu
H=$1; J=$2; REV=${3:-HEAD}
cd "$(dirname "$0")"
D=/usertemp/ti6/ccs6954/iccs27
C=$(git rev-parse --short "$REV")
git cat-file -e "$C:test/experiments/$J" || { echo "$J does not exist in $C" >&2; exit 1; }
[ "$REV" = HEAD ] && ! git diff --quiet HEAD -- . && echo "warning: uncommitted changes are not part of the run" >&2
ID=$(date +%F-%H%M)-$(basename "$J" .sh)
S=tuhh${H#hpc}
if ! ssh -n -o BatchMode=yes $S "test -s $D/src/ttm-$C/COMMIT -a -f $D/src/ttm-$C/test/experiments/$J"; then
  git -C "$(git rev-parse --show-toplevel)" archive --prefix=ttm-$C/ "$C" | ssh -o BatchMode=yes $S "mkdir -p $D/src && tar -x -C $D/src && echo $C > $D/src/ttm-$C/COMMIT"
fi
ssh -n -o BatchMode=yes $S "set -e; O=$D/runs/$ID; T=$D/src/ttm-$C; mkdir -p \$O; cp \$T/test/experiments/$J \$O/job.sh
  { echo id=$ID; echo revision=$REV; echo commit=$C; echo script=$J; echo host=\$(hostname -s); echo start=\$(date -Iseconds)
    echo image=\$(podman image inspect --format '{{.Id}}' tensor:26.04-aocl 2>/dev/null | cut -c1-12)
    echo repeat=\"test/experiments/launch.sh $H $J $C\"; } > \$O/run.txt
  cd \$O && (T=\$T O=\$O setsid nohup bash job.sh > job.out 2>&1 < /dev/null &)"
echo $ID
