#!/bin/sh
# Detached training that resumes from the last checkpoint after a crash (at most 30 times). Run it from any folder (Linux, needs nvidia-smi).
# usage: WAN=/path/to/Wan2.2-TI2V-5B-Diffusers sh run.sh GPU[,GPU...] CONFIG RUN MEM_GB_PER_GPU [extra train.py args]
#   CONFIG is a name in configs/ without .json. Several GPUs: parameters are sharded and the batch in the config is per GPU.
#   Other settings: PYTHON (default python), TEXT (default text_emb.pt).
# stop safely:  touch ../runs/RUN/STOP      log: ../runs/RUN.log
cd "$(dirname "$0")" || exit 1; [ -d "$WAN" ] || { echo "set WAN to the Wan2.2-TI2V-5B-Diffusers folder"; exit 1; }
[ $# -ge 4 ] || { echo "usage: run.sh GPU[,GPU...] CONFIG RUN MEM_GB_PER_GPU [train.py args]"; exit 1; }
g=$1 c=$2 r=$3 m=$4; shift 4; mkdir -p ../runs/$r
[ -f ../runs/$r.pid ] && kill -0 "$(cat ../runs/$r.pid)" 2>/dev/null && { echo "already running"; exit 1; }
rm -f ../runs/$r/STOP; NGPU=$(echo $g | tr , "\n" | wc -l | tr -d " "); PYTHON=${PYTHON:-python}; RUN=$r; NEED=$(( (m + 2) * 1024 ))
# NCCL_NVLS_ENABLE=0 was needed on our H200 machine; set it to 1 to use NVLink SHARP
export NGPU PYTHON RUN NEED WAN NCCL_NVLS_ENABLE=${NCCL_NVLS_ENABLE:-0} CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export RUN_ARGS="configs/$c.json ../runs/$r --text ${TEXT:-text_emb.pt} --mem-gb $m $*"
setsid nohup sh -c 'n=0
while [ $n -lt 30 ]; do
  while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $CUDA_VISIBLE_DEVICES | sort -n | head -1)" -lt $NEED ]; do echo "waiting for $NEED MiB free"; sleep 60; done
  L=""; [ $NGPU -gt 1 ] && L="-m torch.distributed.run --nproc_per_node $NGPU --master_port $($PYTHON -c "import socket; s = socket.socket(); s.bind((str(), 0)); print(s.getsockname()[1])")"
  $PYTHON $L train.py $RUN_ARGS --wan "$WAN" && break
  [ -e ../runs/$RUN/STOP ] && break
  n=$((n+1)); echo "crash $n, restarting in 120 s"; sleep 120
done; echo "supervisor finished"' >> ../runs/$r.log 2>&1 < /dev/null &
echo $! > ../runs/$r.pid; echo "started, log: runs/$r.log"
