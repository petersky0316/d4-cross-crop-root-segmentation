#!/bin/bash
# M3: tomato (near-domain, 4 target classes) on the same 5 arms and the same group-budget
# protocol as M2. Pretraining is NOT repeated here — srcpt_pretrain never sees target data,
# so its checkpoint transfers to any target; train.py's load_compat drops the target-head key
# whose width differs.
#
#   ./m3.sh master            queue + spawn workers
#   GPUS="0 1" SEEDS="0 1" ./m3.sh master
#   DRY=1 ./m3.sh master      print the queue only
#   ./m3.sh worker <gpu>      one consumer (spawned by master)
cd "$(dirname "$0")" || exit 1
PY=${PYTHON:-python}
EP=${EP:-100}; ST=${ST:-250}; VE=${VE:-10}; NV=${NV:-32}
Q=/tmp/d4_m3_queue; LOCK=/tmp/d4_m3.lock
# Checkpoint an eval arm loads. Wheat/tomato keep 'best' (a real val set selects it);
# the rapeseed wave uses 'final' because its val split is a single group, which cannot
# support checkpoint selection at all. Non-default values write sidecar artefacts.
CKPT=${CKPT:-best}
PFX=${PFX:-m3t_}
TGT=${TGT:-tomato}
NAME=${NAME:-$TGT}                       # one queue/log per target, so a second M3 run cannot
Q=/tmp/d4_m3_$NAME                        # truncate the first one's artefacts
LOCK=/tmp/d4_m3_$NAME.lock
LOGF=logs/m3_$NAME.log
SPLITS=${SPLITS:-}                        # rapeseed folds: loboA..loboD ('' = splits.json)
FULLREF=${FULLREF:-1}
# budgets are whole plant units drawn from the 22 training cameras' units
NG_LIST=${NG_LIST:-"4 8 16"}
SRCPT=${SRCPT:-"m2_srcpt_pretrain_bna"}   # source-only pretrains, one per seed

train_run() { # <run> <args...>
  local rn=$1; shift
  echo "[$(date +%m-%d_%H:%M)] START $rn gpu$CUDA_VISIBLE_DEVICES" >> "$LOGF"
  $PY train.py --device "cuda:0" --target "$TGT" --splits_key "$SPLITS" \
      --epochs "$EP" --steps "$ST" \
      --val_every "$VE" --n_val "$NV" --run "$rn" "$@" >> "logs/m3_${rn}.log" 2>&1
  # rc must be captured before the next substitution: "$(date)" inside the echo below resets
  # $? to date's status, which made every rc=0 in m2.log meaningless (route doc 波次 1 实测).
  local rc=$?
  echo "[$(date +%m-%d_%H:%M)] TRAIN_END $rn rc=$rc" >> "$LOGF"
}
ev_run() { # <run> [src]
  local rn=$1 csfx=""
  [ "$CKPT" != best ] && csfx=".$CKPT"
  for pt in test val; do
    $PY train.py --arm eval --run "$rn" --part $pt --ckpt "$CKPT" >> "logs/m3_${rn}.log" 2>&1
  done
  [ "$2" = src ] && $PY train.py --arm eval_src --run "$rn" --ckpt "$CKPT" >> "logs/m3_${rn}.log" 2>&1
  # DONE is only meaningful together with the artefacts it claims to have produced
  local have=""
  for f in "eval_test$csfx.json" "eval_val$csfx.json"; do [ -f "runs/$rn/$f" ] && have="$have $f"; done
  [ "$2" = src ] && { [ -f "runs/$rn/eval_source$csfx.json" ] && have="$have eval_source$csfx.json" \
                      || have="$have MISSING_src"; }
  echo "[$(date +%m-%d_%H:%M)] DONE $rn ckpt=$CKPT artefacts:$have" >> "$LOGF"
}
wait_for() { while [ ! -f "$1" ]; do sleep 30; done; }

# zero-shot eval of a source-only pretrain on this target: same weights, no target training.
# The config must carry target AND splits_key: eval restores both from it, so a zero-shot job
# that inherits the pretrain's wheat/plain config would silently score the wheat test set.
zero_shot() { # <run> <src-ckpt-run>
  local rn=$1 src=$2
  mkdir -p "runs/$rn"
  $PY - "$src" "$rn" "$TGT" "$SPLITS" <<'EOF'
import json, sys
src, dst, tgt, splits = sys.argv[1:5]
cfg = json.load(open(f'runs/{src}/config.json'))
cfg.update({'arm': 'srcpt_pretrain', 'run': dst, 'run_name': dst,
            'target': tgt, 'splits_key': splits})
json.dump(cfg, open(f'runs/{dst}/config.json', 'w'), indent=1)
EOF
  ln -sf "../$src/best.pt" "runs/$rn/best.pt"
  # eval --ckpt final resolves <run>/final.pt, and this dir only ever holds symlinks, so the
  # final anchor must be linked too or a CKPT=final wave silently produces a zero-shot row
  # with no numbers (rapeseed runs on final).
  ln -sf "../$src/final.pt" "runs/$rn/final.pt"
  echo "[$(date +%m-%d_%H:%M)] ZEROSHOT $rn from $src target=$TGT splits=${SPLITS:-primary}" >> "$LOGF"
  ev_run "$rn" src
}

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
  echo "[$(date +%m-%d_%H:%M)] worker gpu$2 idle-exit" >> "$LOGF"
  ;;
master)
  : > "$LOGF"; : > $Q
  SEEDS=${SEEDS:-"0 1 2"}
  ARMS=${ARMS:-"scratch genpt srcpt_finetune coarsemix hiermix"}
  bi=0
  for s in $SEEDS; do
    pre="${SRCPT}_s$s"
    dep="wait_for runs/$pre/final.pt;"
    echo "$dep zero_shot ${PFX}zeroshot_s$s $pre" >> $Q
    # only the warm-started arms need the pretrain; the rest must not queue behind it
    [ "$FULLREF" = 1 ] && echo "train_run ${PFX}fullref_b1.0_s$s --arm scratch --budget 1.0 --seed $s; ev_run ${PFX}fullref_b1.0_s$s" >> $Q
    for ng in $NG_LIST; do
      bi=$((bi + 1))
      for a in $ARMS; do
        rn="${PFX}${a}_g${ng}_s$s"
        # eval_src only means something for arms that actually train the source head.
        # Mixed arms must repeat M2's 8+8 explicitly: train.py's --b_dom default is 4, which
        # would hand the external-validation arms a different recipe from the wheat method arm.
        case $a in
          srcpt_finetune) ex="--warm runs/$pre/final.pt"; srev=src; d=$dep ;;
          coarsemix|hiermix) ex="--b_tgt 8 --b_dom 8"; srev=src; d="" ;;
          *) ex=""; srev=""; d="" ;;
        esac
        echo "$d train_run $rn --arm $a --n_groups $ng --budget_seed $((s * 10 + bi)) --seed $s $ex; ev_run $rn $srev" >> $Q
      done
    done
  done
  echo "queue: $(wc -l < $Q) jobs on target=$TGT"
  [ "${DRY:-0}" = 1 ] && sed -n '1,8p' $Q && exit 0
  SELF="$(pwd)/$(basename "$0")"
  for g in ${GPUS:-0 1 2 3}; do
    setsid nohup "$SELF" worker $g >> "logs/m3_${NAME}_worker$g.log" 2>&1 < /dev/null &
  done
  echo "[$(date +%m-%d_%H:%M)] workers launched: ${GPUS:-0 1 2 3}" >> "$LOGF"
  wait
  echo "[$(date +%m-%d_%H:%M)] M3 ALL DONE" >> "$LOGF"
  ;;
esac
