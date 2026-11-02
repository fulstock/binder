#!/bin/bash
# Partial-supervision simulation on NEREL (conf/partial/README.md). Run from the repo root, in the binder env.
#   bash conf/partial/run_sim.sh smoke   # tiny encoder, 20 steps: checks the pipeline end to end
#   bash conf/partial/run_sim.sh all     # R0 → predictions on B → B-missed → four arms
set -e
NEREL=/home/student1/data/NEREL-binder
SIM=/home/student1/data/NEREL-partial-sim
CK=./checkpoints/partial-sim

run() {   # each run_ner.py call reads its datasets fresh
    rm -rf "$HOME/.cache/huggingface/datasets"
    python run_ner.py "conf/partial/$1.json" 2>&1 | tee "$CK/$1.log"
}

mkdir -p "$CK"
[ -f "$SIM/A.json" ] || python data_preproc/make_partial_nerel.py split --train "$NEREL/train.json" --out "$SIM"

case "$1" in
smoke)
    python data_preproc/make_partial_nerel.py build --out "$SIM" --mode random --keep 0.2
    run smoke_tiny
    ;;
all)
    run R0
    run R0_predict_B
    python data_preproc/make_partial_nerel.py build --out "$SIM" --mode missed \
        --predictions "$CK/R0_predict_B/predict_predictions.json" | tee "$CK/build_missed.log"
    for arm in F0_A Fa_A_Bmissed_fullloss Fb_A_Bmissed_partialloss Fc_A_Bfull; do
        run "$arm"
    done
    grep -H "test_f1\|test_precision\|test_recall" "$CK"/*/all_results.json || true
    ;;
*)
    echo "usage: $0 smoke|all"; exit 1
    ;;
esac
