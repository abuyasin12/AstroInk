#!/usr/bin/env bash
# Tune the LM weight / length bonus for an ink model on a validation split, then decode the tests.
#   bash training/scripts/tune_ink_lm.sh NAME MODEL LM VALID_SPLIT "TEST_SPLITS" [LIMIT]
# Beam 4 with n-best LM rescoring (decode_experiments.py); choice on VALID only (first LIMIT lines).
set -uo pipefail
cd /workspace/asterink
NAME=$1; MODEL=$2; LM=$3; VALID=$4; TESTS=$5; LIMIT=${6:-600}
best=""; bestcer=9
for w in 0.0 0.2 0.4 0.6 0.9; do
  for b in 0.0 0.3 0.6; do
    [ "$w" = "0.0" ] && [ "$b" != "0.0" ] && continue
    n="${NAME}_tune_w${w}_b${b}"
    python -u training/scripts/decode_experiments.py --name "$n" --models "$MODEL" --split "$VALID" --ids= \
        --limit "$LIMIT" --beam 4 --lm "$LM" --lm-weight "$w" --len-bonus "$b" --lm-rescore --device cuda > /dev/null 2>&1
    cer=$(python3 -c "import json; print(json.load(open('runs/exp/$n.json'))['cer'])")
    echo "w=$w b=$b cer=$cer"
    if python3 -c "import sys; sys.exit(0 if $cer < $bestcer else 1)"; then bestcer=$cer; best="$w $b"; fi
  done
done
set -- $best
echo "chosen w=$1 b=$2 (valid cer $bestcer)"
for s in $TESTS; do
  python -u training/scripts/decode_experiments.py --name "${NAME}_$(echo $s | tr / _)" --models "$MODEL" --split "$s" \
      --ids= --limit 0 --beam 4 --lm "$LM" --lm-weight "$1" --len-bonus "$2" --lm-rescore --device cuda > /dev/null 2>&1
  python3 -c "import json; d=json.load(open('runs/exp/${NAME}_$(echo $s | tr / _).json')); print('$s', d['cer'], d['exprate'])"
done
