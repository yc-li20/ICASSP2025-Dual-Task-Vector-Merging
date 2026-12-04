#!/bin/bash
# Write slurm/exp_list_<name>.txt, one "run_name|test_fold|extra args" line per job.
#   bash slurm/gen_exp_list.sh adress     # main comparison + pruning
#   bash slurm/gen_exp_list.sh adresso    # main comparison
#   bash slurm/gen_exp_list.sh process    # three-class comparison
#   bash slurm/gen_exp_list.sh lowres     # low-resource, use with DSET=adress or DSET=adresso
set -e
NAME=${1:?usage: gen_exp_list.sh adress|adresso|process|lowres}
OUT="$(dirname "$0")/exp_list_${NAME}.txt"
: > "$OUT"

DUAL="--use_emo --use_asr --learn_lambda"

emit () {  # emit <run_name> <n_seeds> <args...>
    local run=$1 n_seeds=$2; shift 2
    for s in $(seq 0 $((n_seeds - 1))); do
        for f in 0 1 2 3 4; do
            echo "${run}_s${s}|${f}|--seed ${s} $*" >> "$OUT"
        done
    done
}

main_table () {  # main_table <n_seeds>
    emit base_only   "$1"
    emit lora        "$1" --lora_r 8
    emit full_ft     "$1" --full_ft --layer_mode weighted --epochs 15
    emit emo_only    "$1" --use_emo --learn_lambda
    emit asr_only    "$1" --use_asr --learn_lambda
    emit merge_dual  "$1" $DUAL
    emit dual_lora   "$1" $DUAL --lora_r 8
}

case "$NAME" in
    adress)
        main_table 5
        emit prune_front2 3 $DUAL --prune "0,$(seq -s, 3 23)"
        emit prune_front4 3 $DUAL --prune "0,$(seq -s, 5 23)"
        emit prune_back2  3 $DUAL --prune "$(seq -s, 0 21)"
        emit prune_back4  3 $DUAL --prune "$(seq -s, 0 19)"
        ;;
    adresso) main_table 5 ;;
    process) main_table 3 ;;
    lowres)
        for n in 20 40 80; do
            emit base_n${n} 3 --n_train_spk "$n"
            emit dual_n${n} 3 $DUAL --n_train_spk "$n"
        done
        ;;
    *) echo "unknown list: $NAME"; exit 1 ;;
esac
echo "$OUT: $(wc -l < "$OUT") jobs"
