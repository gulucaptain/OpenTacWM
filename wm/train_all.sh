#!/bin/sh
# Trains the three models one after another with identical settings (configs/*_5gpu.json: 12 clips per GPU, 60 per step on 5 GPUs, 4,000 steps, about 47 GB per GPU).
# usage: WAN=/path/to/Wan2.2-TI2V-5B-Diffusers sh train_all.sh [GPUS, default 0,1,2,3,4]
# Rerunning it continues unfinished runs. Stop safely: touch ../runs/QUEUE_STOP and then ../runs/<current run>/STOP
cd "$(dirname "$0")" || exit 1; R=../runs; G=${1:-0,1,2,3,4}; mkdir -p $R; rm -f $R/QUEUE_STOP
for x in "b_touch_mixed B" "c_touch_finger C" "a_no_touch A"; do set -- $x; [ -e $R/$2/weights_4000.pt ] && continue; date; echo "start $2"
  sh run.sh $G ${1}_5gpu $2 47 --workers 8 --save-every 150 --val-every 200 --keep-every 1000 --hang-s 600 || exit 1
  while kill -0 $(cat $R/$2.pid) 2>/dev/null; do sleep 10; done
  [ -e $R/QUEUE_STOP ] && { echo "queue stopped"; exit 0; }
  [ -e $R/$2/weights_4000.pt ] || { echo "$2 did not finish, see runs/$2.log"; exit 1; }
done; echo "all three models trained"
