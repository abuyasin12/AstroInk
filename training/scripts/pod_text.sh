#!/usr/bin/env bash
# GPU sessions for text recognition in more scripts (2026-11-14).
# One pod per phase, repo at /workspace/asterink, sources fetched on the pod into /root/src.
#
#   bash training/scripts/pod_text.sh latin   # UNIPEN + PluColl (+ BRUSH) ink: open and nc model
#   bash training/scripts/pod_text.sh rimes   # RIMES 2011 French line images (nc)
#   bash training/scripts/pod_text.sh casia   # CASIA OLHWDB Chinese ink (nc); zips in /root/src/casia
#   bash training/scripts/pod_text.sh retrace # overschrijf-tool experiment, on the latin pod after "latin"
set -euo pipefail
cd /workspace/asterink
PY="python -u"
SRC=/root/src
mkdir -p "$SRC" runs/opt runs/exp

ink_eval() {  # ink_eval <run> <split>...
  local run=$1; shift
  for s in "$@"; do
    $PY training/scripts/decode_experiments.py --name "${run}_$(echo "$s" | tr / _)" --models "runs/opt/$run/best.pt" \
        --split "$s" --ids= --limit 0 --device cuda >> "runs/opt/$run/eval.log" 2>&1
  done
}

case "$1" in
  latin)
    pip install -q --break-system-packages gdown
    ( cd "$SRC"
      curl -sSL -o unipen.tgz "https://zenodo.org/records/1195803/files/unipen-CDROM-train_r01_v07.tgz?download=1"
      echo "1f9037c57b92592a79caa2c34ab82fdc  unipen.tgz" | md5sum -c
      tar -xzf unipen.tgz --no-same-owner
      curl -sSL -o plucoll.tgz "https://zenodo.org/records/7894283/files/Plucoll-hwr-lbl.tgz?download=1"
      tar -xzf plucoll.tgz --no-same-owner
      gdown -q 1NIIXDfmpUhI6i80Dg2363PIdllY7FRVQ -O brush.zip && unzip -q brush.zip -d brush )
    $PY training/scripts/build_latin_ink_cache.py --unipen "$SRC/unipen/CDROM/train_r01_v07" --plucoll "$SRC" \
        --out data/cache --workers 12 > runs/opt/latin-cache.log 2>&1
    $PY training/scripts/build_brush_cache.py --src "$(find "$SRC/brush" -maxdepth 3 -type d -name BRUSH | head -1)" \
        --out data/cache/brush > runs/opt/brush-cache.log 2>&1
    T=(--cache data/cache --valid unipen/valid --valid-ids= --d-model 384 --enc-layers 10 --dec-layers 3 --heads 6
       --steps 30000 --warmup 1000 --eval-every 2000 --eval-limit 0 --workers 6 --snapshots --image-view --resume)
    mkdir -p runs/opt/latin-nc runs/opt/latin-open
    # nc: everything, warm start from the English BRUSH model (itself from the maths encoder).
    $PY training/scripts/train.py --run runs/opt/latin-nc "${T[@]}" --train unipen/train,plucoll/train,brush/train \
        --lr 3e-4 --init runs/opt/brush-ws/best.pt >> runs/opt/latin-nc/stdout.log 2>&1 &
    # open: only data whose terms allow a distributed model (UNIPEN, PluColl), from scratch, so
    # nothing derives from nc data (B1).
    $PY training/scripts/train.py --run runs/opt/latin-open "${T[@]}" --train unipen/train,plucoll/train \
        --lr 7e-4 >> runs/opt/latin-open/stdout.log 2>&1 &
    wait
    ink_eval latin-nc unipen/test plucoll/test brush/test &
    ink_eval latin-open unipen/test plucoll/test brush/test &
    wait; echo done > runs/opt/latin.done ;;
  rimes)
    ( cd "$SRC"
      curl -sSL -o rimes.zip "https://zenodo.org/records/10805048/files/RIMES-2011-Lines%20.zip?download=1"
      echo "42983681a1d5b5b778481c54f09419f9  rimes.zip" | md5sum -c )
    $PY training/scripts/build_rimes_lines.py --zip "$SRC/rimes.zip" --out data/cache/rimes --workers 12 \
        > runs/opt/rimes-cache.log 2>&1
    R=(--script latin --cache data/cache/rimes --sets "rimes_train;rimes_valid;rimes_test" --epochs 60
       --width-sum 56000 --lr 1.5e-3 --eval-every 4 --workers 6)
    $PY training/scripts/train_arabic.py "${R[@]}" --run runs/opt/rimes > runs/opt/rimes.log 2>&1
    echo done > runs/opt/rimes.done ;;
  casia)
    $PY training/scripts/build_casia_cache.py --raw "$SRC/casia" --out data/cache --synth 200000 --workers 14 \
        > runs/opt/casia-cache.log 2>&1
    mkdir -p runs/opt/zh
    $PY training/scripts/train.py --run runs/opt/zh --cache data/cache --train casia/train,casia/synth \
        --valid casia/valid --valid-ids= --d-model 384 --enc-layers 10 --dec-layers 3 --heads 6 --steps 60000 \
        --lr 7e-4 --warmup 2000 --max-points 1600 --eval-every 3000 --eval-limit 0 --workers 10 --snapshots \
        --image-view --resume >> runs/opt/zh/stdout.log 2>&1
    ink_eval zh casia/test13 casia/test2x
    echo done > runs/opt/casia.done ;;
  arabic2)
    # Arabic line images + Muharaf (public part); more KITAB-Bench test sets (ADAB, Muharaf).
    # KHATT zip uploaded to $SRC/ar/archive.zip; the old model to runs/opt/arabic/best.pt.
    pip install -q --break-system-packages huggingface_hub pyarrow
    mkdir -p "$SRC/ar/khatt"
    ( cd "$SRC/ar/khatt" && unzip -q -o ../archive.zip )
    python - <<'PYEOF'
from huggingface_hub import snapshot_download
for rid in ["gagan3012/OnlineKhatt", "aamijar/muharaf-public"] + \
           [f"ahmedheakl/arocrbench_{n}" for n in ("onlinekhatt", "khatt", "adab", "muharaf")]:
    snapshot_download(rid, repo_type="dataset", local_dir=f"/root/src/ar/{rid.replace('/', '_')}")
PYEOF
    $PY training/scripts/build_arabic_lines.py --root "$SRC/ar" --out data/cache/arabic2 --workers 14 \
        > runs/opt/arabic2-cache.log 2>&1
    TESTS="okhatt_test,kitab_onlinekhatt,kitab_khatt,kitab_adab,kitab_muharaf,muharaf_test"
    A=(--cache data/cache/arabic2 --epochs 40 --width-sum 56000 --lr 1.5e-3 --eval-every 4 --workers 6)
    # the old model on the new test sets (same training data as before: KHATT + OnlineKhatt)
    $PY training/scripts/train_arabic.py "${A[@]}" --run runs/opt/arabic --eval-only v2_ \
        --sets "khatt_train,okhatt_train;okhatt_dev,khatt_val;$TESTS" > runs/opt/arabic-v2eval.log 2>&1
    $PY training/scripts/train_arabic.py "${A[@]}" --run runs/opt/arabic-mu \
        --sets "khatt_train,okhatt_train,muharaf_train;okhatt_dev,khatt_val;$TESTS" > runs/opt/arabic-mu.log 2>&1
    # one model per GPU: a second one (hidden 384) ran out of the 24 GB next to it (RIMES, 2026-11-14)
    echo done > runs/opt/arabic2.done ;;
  retrace)
    # Experiment: the same UNIPEN + PluColl samples, drawn as images and traced back to ink with the
    # overschrijf-tool. latin-rt trains on the traced copy exactly as latin-open trains on the real
    # ink; both are tested on real ink. Model selection on traced valid (no real ink seen at all).
    for s in unipen/train unipen/valid unipen/test plucoll/train plucoll/test; do
      $PY training/scripts/build_retrace_cache.py --src "data/cache/$s" --out "data/cache/${s/\//_rt/}" \
          --workers 16 >> runs/opt/retrace-cache.log 2>&1
    done
    # wait for the two latin trainings, then do what the latin phase would have done after them
    while pgrep -f "[t]rain.py --run runs/opt/latin-" > /dev/null; do sleep 60; done
    if [ ! -f runs/opt/latin.done ]; then
      ink_eval latin-nc unipen/test plucoll/test brush/test &
      ink_eval latin-open unipen/test plucoll/test brush/test &
      wait; echo done > runs/opt/latin.done
    fi
    mkdir -p runs/opt/latin-rt
    $PY training/scripts/train.py --run runs/opt/latin-rt --cache data/cache --valid unipen_rt/valid --valid-ids= \
        --d-model 384 --enc-layers 10 --dec-layers 3 --heads 6 --steps 30000 --warmup 1000 --eval-every 2000 \
        --eval-limit 0 --workers 12 --snapshots --image-view --resume --train unipen_rt/train,plucoll_rt/train \
        --lr 7e-4 >> runs/opt/latin-rt/stdout.log 2>&1
    ink_eval latin-rt unipen/test plucoll/test unipen_rt/test
    ink_eval latin-open unipen_rt/test
    echo done > runs/opt/retrace.done ;;
esac
