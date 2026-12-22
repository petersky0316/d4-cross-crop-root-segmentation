#!/bin/bash
# M2: revised grid (see "M2 预注册修订" in the D4 route doc).
#   Budget = whole leak-free groups: 15 / 40 / 80 / 125 of 1244 (1.2 / 3.2 / 6.4 / 10.0 %),
#   independent subset per (budget, seed); mixed arms target-step-matched at 8 target +
#   8 source patches; checkpoints selected on lateral Dice over 32 val images.
# 4-GPU dynamic queue; no idle lanes.
cd "$(dirname "$0")" || exit 1
SELF="$(pwd)/$(basename "$0")"   # workers re-exec themselves; $0 is relative when called as "bash m2.sh"
PY=${PYTHON:-python}
EP=${EP:-100}; ST=${ST:-250}; VE=${VE:-10}; NV=${NV:-32}
Q=/tmp/d4_m2_queue; LOCK=/tmp/d4_m2.lock
PFX=${PFX:-m2_}   # keep M1 artefacts untouched
MIX="--b_tgt 8 --b_dom 8"
ABL=${ABL:-40}     # ablations at the second budget point

train_run() { # <run> <args...>
  local rn=$1; shift
  echo "[$(date +%m-%d_%H:%M)] START $rn gpu$CUDA_VISIBLE_DEVICES" >> logs/m2.log
  $PY train.py --device "cuda:0" --epochs "$EP" --steps "$ST" --val_every "$VE" \
      --n_val "$NV" --run "$rn" "$@" >> "logs/m2_${rn}.log" 2>&1
  local rc=$? ts; ts=$(date +%m-%d_%H:%M)   # $(date) inside the echo resets $?, so read both first
  echo "[$ts] TRAIN_END $rn rc=$rc" >> logs/m2.log
}
ev_run() { # <run> [src]  -- DONE only if this run's own artifacts exist
  local rn=$1 rc ts miss=""
  for pt in test val; do
    $PY train.py --arm eval --run "$rn" --part $pt >> "logs/m2_${rn}.log" 2>&1
    rc=$?; ts=$(date +%m-%d_%H:%M)
    echo "[$ts] EVAL_END $rn part=$pt rc=$rc" >> logs/m2.log
  done
  if [ "$2" = src ]; then
    $PY train.py --arm eval_src --run "$rn" >> "logs/m2_${rn}.log" 2>&1
    rc=$?; ts=$(date +%m-%d_%H:%M)
    echo "[$ts] EVAL_END $rn part=src rc=$rc" >> logs/m2.log
  fi
  for f in "runs/$rn/final.pt" "runs/$rn/eval_test.json" "runs/$rn/eval_val.json" \
           $([ "$2" = src ] && echo "runs/$rn/eval_source.json"); do
    [ -f "$f" ] || miss="$miss $f"
  done
  ts=$(date +%m-%d_%H:%M)
  if [ -z "$miss" ]; then
    echo "[$ts] DONE $rn" >> logs/m2.log
  else
    echo "[$ts] DONE_FAIL $rn missing:$miss" >> logs/m2.log
  fi
}
wait_for() { while [ ! -f "$1" ]; do sleep 30; done; }

case "${1:-master}" in
worker)
  export CUDA_VISIBLE_DEVICES=$2
  while :; do
    # A "# PARKED(...)" head line must not be consumed: the old unconditional tail deleted it and
    # the shell evaluated the comment as an empty job, losing the park decision with its reason.
    job=$(flock $LOCK -c "$PY pop_active.py $Q")
    [ -z "$job" ] && break
    eval "$job"
  done
  echo "[$(date +%m-%d_%H:%M)] worker gpu$2 idle-exit" >> logs/m2.log
  ;;
master)
  : > logs/m2.log; : > $Q
  SEEDS=${SEEDS:-"0 1 2"}
  NG_LIST=${NG_LIST:-"15 40 80 125"}
  ARMS=${ARMS:-"scratch genpt srcpt_finetune coarsemix hiermix"}
  for s in $SEEDS; do          # pretraining first: it gates every finetune job
    echo "train_run ${PFX}srcpt_pretrain_bna_s$s --arm srcpt_pretrain --seed $s; ev_run ${PFX}srcpt_pretrain_bna_s$s src" >> $Q
  done
  for s in $SEEDS; do
    echo "train_run ${PFX}fullref_b1.0_s$s --arm scratch --budget 1.0 --seed $s; ev_run ${PFX}fullref_b1.0_s$s src" >> $Q
    bi=0
    for ng in $NG_LIST; do
      bs=$((s * 10 + bi)); bi=$((bi + 1))
      for a in $ARMS; do
        rn="${PFX}${a}_g${ng}_s${s}"; dep=""; ex="--n_groups $ng --budget_seed $bs"; src=""
        case $a in
          srcpt_finetune) ex="$ex --warm runs/${PFX}srcpt_pretrain_bna_s$s/final.pt"; src=src; dep="wait_for runs/${PFX}srcpt_pretrain_bna_s$s/final.pt;" ;;
          coarsemix)      ex="$ex $MIX" ;;
          hiermix)        ex="$ex $MIX"; src=src ;;
          *)              ex="$ex --b_tgt 8"; src=src ;;
        esac
        echo "$dep train_run $rn --arm $a --seed $s $ex; ev_run $rn $src" >> $Q
      done
    done
    # ablations at $ABL groups: which term of the hierarchy loss carries any gain
    echo "train_run ${PFX}abNoReplay_g${ABL}_s$s --arm hiermix --n_groups $ABL --budget_seed $((s * 10 + 1)) --b_tgt 8 --b_dom 0; ev_run ${PFX}abNoReplay_g${ABL}_s$s src" >> $Q
    echo "train_run ${PFX}abNohier_g${ABL}_s$s --arm hiermix --n_groups $ABL --budget_seed $((s * 10 + 1)) $MIX --lam_h 0; ev_run ${PFX}abNohier_g${ABL}_s$s src" >> $Q
    echo "train_run ${PFX}abNos_g${ABL}_s$s --arm hiermix --n_groups $ABL --budget_seed $((s * 10 + 1)) $MIX --lam_s 0; ev_run ${PFX}abNos_g${ABL}_s$s src" >> $Q
    echo "train_run ${PFX}hiermix44_g${ABL}_s$s --arm hiermix --n_groups $ABL --budget_seed $((s * 10 + 1)) --b_tgt 4 --b_dom 4; ev_run ${PFX}hiermix44_g${ABL}_s$s src" >> $Q
    echo "train_run ${PFX}hiermixD_g${ABL}_s$s --arm hiermix --n_groups $ABL --budget_seed $((s * 10 + 1)) $MIX --hier_detach 1; ev_run ${PFX}hiermixD_g${ABL}_s$s src" >> $Q
  done
  echo "queue: $(wc -l < $Q) jobs"
  [ "${DRY:-0}" = 1 ] && sed -n '1,14p' $Q && exit 0
  for g in ${WORKERS:-"0 1 2 3"}; do setsid nohup "$SELF" worker $g >> logs/m2_worker$g.log 2>&1 < /dev/null & done
  echo "[$(date +%m-%d_%H:%M)] workers launched: ${WORKERS:-0 1 2 3}" >> logs/m2.log
  ;;
esac
