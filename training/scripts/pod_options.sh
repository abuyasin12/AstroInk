#!/usr/bin/env bash
# GPU session for the improvement options of 2026-11-13.
# Runs on a Runpod pod with the repo at /workspace/asterink (pod-local disk, no network volume).
#
#   bash training/scripts/pod_options.sh prep      # decomposition (GPU) + LM corpus (CPU), then LMs
#   bash training/scripts/pod_options.sh pair1     # fine-tunes: control and +decomposed (parallel)
#   bash training/scripts/pod_options.sh pair2     # R2L decoder and image view (parallel)
# Every fine-tune warm-starts from nc-v2 (best.pt) with the same schedule, so the control run
# separates "more training" from the effect of each option.
set -euo pipefail
cd /workspace/asterink
PY="python -u"
NCV2=runs/pod/nc-v2/best.pt
BASE="mathwriting/train,mathwriting/synthetic,mathwriting/symbols"
COMMON=(--cache data/cache --d-model 384 --enc-layers 10 --dec-layers 3 --heads 6 --steps 20000 --lr 3e-4
        --warmup 1000 --eval-every 2000 --eval-limit 2000 --workers 5 --snapshots --init "$NCV2")

ft() {  # ft <run> [extra train.py args]
  local run=$1; shift
  mkdir -p "runs/opt/$run"
  cp runs/pod/nc-v2/vocab.json "runs/opt/$run/vocab.json"  # same token ids as the warm start
  $PY training/scripts/train.py --run "runs/opt/$run" "${COMMON[@]}" --resume "$@" >> "runs/opt/$run/stdout.log" 2>&1
}

case "$1" in
  prep)
    mkdir -p data/lm runs/opt
    ( for i in 0 1 2 3 4 5 6 7; do
        f=$(curl -s https://huggingface.co/api/datasets/open-web-math/open-web-math/tree/main/data \
            | python -c "import json,sys; print(json.load(sys.stdin)[$i]['path'])")
        curl -sL -o "data/lm/owm-$i.parquet" "https://huggingface.co/datasets/open-web-math/open-web-math/resolve/main/$f"
        echo "$f" >> data/lm/owm-sources.txt
      done
      for i in 0 1 2 3 4 5 6 7; do
        $PY training/scripts/build_lm_corpus.py "data/lm/owm-$i.txt" "data/lm/owm-$i.parquet" > "data/lm/owm-$i.log" 2>&1 &
      done
      wait
      cat data/lm/owm-?.txt | awk '!seen[$0]++' > data/lm/owm.txt
      wc -l data/lm/owm.txt ) > runs/opt/lm-corpus.log 2>&1 &
    $PY training/scripts/build_decomposed.py --ckpt "$NCV2" --split mathwriting/train \
        --out data/cache/mathwriting/decomposed > runs/opt/decomposed.log 2>&1
    wait
    $PY training/scripts/train_lm.py --out runs/opt/lm-nc --splits mathwriting/train,mathwriting/synthetic \
        --epochs 4 > runs/opt/lm-nc.log 2>&1 &
    $PY training/scripts/train_lm.py --out runs/opt/lm-web --text data/lm/owm.txt \
        --splits mathwriting/train,mathwriting/synthetic --epochs 4 > runs/opt/lm-web.log 2>&1 &
    wait
    echo prep-done > runs/opt/prep.done ;;
  pair1)
    ft ctl --train "$BASE" &
    ft dec --train "$BASE,mathwriting/decomposed" &
    wait; echo done > runs/opt/pair1.done ;;
  pair2)
    ft r2l --train "$BASE,mathwriting/decomposed" --reverse &
    ft img --train "$BASE,mathwriting/decomposed" --image-view &
    wait; echo done > runs/opt/pair2.done ;;
  pair3)
    # + CROHME train (8.9k real formulas, repeated 10x so it is not drowned by 900k others).
    CR=$(printf 'crohme/train,%.0s' {1..10}); CR=${CR%,}
    DATA="$BASE,mathwriting/decomposed,$CR"
    # v2 line: continue from the better of img / dec (last valid-unseen eval in their logs)
    last() { grep att_cer "runs/opt/$1/stdout.log" | tail -n 1 | sed "s/.*'att_cer': \([0-9.]*\).*/\1/"; }
    if python -c "import sys; sys.exit(0 if float('$(last img)') < float('$(last dec)') else 1)"; then
      SRC=img; EXTRA=(--image-view)
    else
      SRC=dec; EXTRA=()
    fi
    echo "v2 line starts from $SRC" > runs/opt/pair3.choice
    for r in cr2 cr1; do mkdir -p runs/opt/$r; cp runs/pod/nc-v2/vocab.json runs/opt/$r/vocab.json; done
    $PY training/scripts/train.py --run runs/opt/cr2 --cache data/cache --d-model 384 --enc-layers 10 --dec-layers 3 \
        --heads 6 --steps 20000 --lr 2e-4 --warmup 1000 --eval-every 2000 --eval-limit 2000 --workers 5 --snapshots \
        --init runs/opt/$SRC/best.pt "${EXTRA[@]}" --resume --train "$DATA" >> runs/opt/cr2/stdout.log 2>&1 &
    $PY training/scripts/train.py --run runs/opt/cr1 --cache data/cache --d-model 256 --enc-layers 8 --dec-layers 3 \
        --heads 4 --steps 20000 --lr 3e-4 --warmup 1000 --eval-every 2000 --eval-limit 2000 --workers 5 --snapshots \
        --init runs/pod/nc-v1/best.pt --resume --train "$DATA" >> runs/opt/cr1/stdout.log 2>&1 &
    wait; echo done > runs/opt/pair3.done ;;
  v3)
    # A larger model from scratch with everything that helped: image view, decomposed
    # formulas, CROHME train, and time dropout (robust to inks without usable timestamps).
    STEPS=${2:-90000}
    CR=$(printf 'crohme/train,%.0s' {1..10}); CR=${CR%,}
    mkdir -p runs/opt/v3; cp runs/pod/nc-v2/vocab.json runs/opt/v3/vocab.json
    $PY training/scripts/train.py --run runs/opt/v3 --cache data/cache --d-model 512 --enc-layers 12 --dec-layers 3 \
        --heads 8 --steps "$STEPS" --lr 7e-4 --warmup 4000 --eval-every 5000 --eval-limit 2000 --workers 12 \
        --snapshots --image-view --time-dropout 0.15 --resume \
        --train "$BASE,mathwriting/decomposed,$CR" >> runs/opt/v3/stdout.log 2>&1
    echo done > runs/opt/v3.done ;;
  brush)
    # nc reference model for English handwriting (BRUSH, non-commercial research only; see
    # build_brush_cache.py). Same architecture as cr2; the warm start takes the encoder from the
    # maths model (decoder embedding and output differ in size and start fresh), the control
    # starts from scratch, so the run pair shows how much the maths ink transfers.
    T=(--cache data/cache --train brush/train --valid brush/valid --d-model 384 --enc-layers 10 --dec-layers 3
       --valid-ids= --heads 6 --steps 12000 --warmup 1000 --eval-every 1000 --eval-limit 0 --workers 6 --snapshots
       --image-view)
    mkdir -p runs/opt/brush-ws runs/opt/brush-scratch
    $PY training/scripts/train.py --run runs/opt/brush-ws "${T[@]}" --lr 3e-4 --init runs/opt/cr2/best.pt --resume \
        >> runs/opt/brush-ws/stdout.log 2>&1 &
    $PY training/scripts/train.py --run runs/opt/brush-scratch "${T[@]}" --lr 7e-4 --resume \
        >> runs/opt/brush-scratch/stdout.log 2>&1 &
    wait; echo done > runs/opt/brush.done ;;
  brushsyn)
    # brush-ws + 60k lines composed from train writers' own letters with unseen words
    # (build_brush_synth.py). Selection on the valid lines whose text is NOT in train: those
    # measure reading, the other ones mostly measure memory.
    python -c "import json,glob; [print(m['id']) for f in glob.glob('data/cache/brush/valid/*.meta.jsonl') for m in map(json.loads, open(f)) if not m['seen_text']]" > runs/opt/brush_valid_unseen_ids.txt
    mkdir -p runs/opt/brush-syn; cp runs/opt/brush-ws/vocab.json runs/opt/brush-syn/
    $PY training/scripts/train.py --run runs/opt/brush-syn --cache data/cache --train brush/train,brush/train,brush/synth \
        --valid brush/valid --valid-ids runs/opt/brush_valid_unseen_ids.txt --d-model 384 --enc-layers 10 --dec-layers 3 \
        --heads 6 --steps 10000 --lr 2e-4 --warmup 500 --eval-every 1000 --eval-limit 0 --workers 6 --snapshots \
        --image-view --init runs/opt/brush-ws/best.pt --resume >> runs/opt/brush-syn/stdout.log 2>&1
    echo done > runs/opt/brushsyn.done ;;
esac
