#!/bin/bash
# M1: single target (wheat), budget 0.1, seed 0, six arms + full-label reference.
# Each lane is one GPU; evals run right after their training job.
cd "$(dirname "$0")" || exit 1
PY=${PYTHON:-python}
EP=${EP:-100}; ST=${ST:-250}; VE=${VE:-5}

run() {  # run <gpu> <log-tag> <args...>
  local gpu=$1 tag=$2; shift 2
  echo "[$(date +%H:%M:%S)] START $tag gpu$gpu $*" >> logs/m1.log
  $PY train.py --device "cuda:$gpu" --epochs "$EP" --steps "$ST" --val_every "$VE" "$@" \
      >> "logs/m1_${tag}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END   $tag rc=$?" >> logs/m1.log
}

ev() {   # ev <gpu> <run-name> [src]
  local gpu=$1 rn=$2
  $PY train.py --arm eval --run "$rn" --part test --device "cuda:$gpu" >> "logs/m1_eval_${rn}.log" 2>&1
  $PY train.py --arm eval --run "$rn" --part val  --device "cuda:$gpu" >> "logs/m1_eval_${rn}.log" 2>&1
  if [ "$3" = src ]; then
    $PY train.py --arm eval_src --run "$rn" --device "cuda:$gpu" >> "logs/m1_eval_${rn}.log" 2>&1
  fi
}

lane_a() {
  run 0 srcpt_pretrain --arm srcpt_pretrain --seed 0
  ev 0 srcpt_pretrain_bna_s0 src
  run 0 srcpt_finetune --arm srcpt_finetune --budget 0.1 --seed 0 \
      --warm runs/srcpt_pretrain_bna_s0/final.pt
  ev 0 srcpt_finetune_b0.1_s0 src
}
lane_b() {
  run 1 hiermix --arm hiermix --budget 0.1 --seed 0
  ev 1 hiermix_b0.1_s0 src
  run 1 coarsemix --arm coarsemix --budget 0.1 --seed 0
  ev 1 coarsemix_b0.1_s0
}
lane_c() {
  run 2 scratch --arm scratch --budget 0.1 --seed 0
  ev 2 scratch_b0.1_s0 src
  run 2 genpt --arm genpt --budget 0.1 --seed 0
  ev 2 genpt_b0.1_s0 src
}
lane_d() {
  run 3 fullref --arm scratch --budget 1.0 --seed 0 --run fullref_b1.0_s0
  ev 3 fullref_b1.0_s0 src
}

mkdir -p logs
: > logs/m1.log
lane_a & lane_b & lane_c & lane_d &
wait
echo "[$(date +%H:%M:%S)] M1 ALL LANES DONE" >> logs/m1.log
