#!/usr/bin/env bash
# 生成实验清单 csd3/exp_list.txt：每行一个实验(含种子)，供作业数组逐行执行。
# 用法（登录节点）： bash csd3/gen_exp_list.sh
source "$(dirname "$0")/env.sh"
PRUNE="0,2,4,6,8,10,12,14,16,18,20,22"
OUT="$CODE/csd3/exp_list.txt"; : > "$OUT"

emit () {  # $1=名字 其余=参数
  name=$1; shift
  for s in 0 1 2; do
    echo "$name|$s|$*" >> "$OUT"
  done
}

emit proposal              --use_emo --use_asr --lora_r 8 --prune "$PRUNE" --learn_lambda
emit base_only             --lora_r 8 --learn_lambda
emit emo_only              --use_emo --lora_r 8 --prune "$PRUNE" --learn_lambda
emit asr_only              --use_asr --lora_r 8 --prune "$PRUNE" --learn_lambda
emit merge_noprune_nolora  --use_emo --use_asr --learn_lambda
emit proposal_noprune      --use_emo --use_asr --lora_r 8 --learn_lambda
emit proposal_nolora       --use_emo --use_asr --prune "$PRUNE" --learn_lambda
emit fixed_lambda          --use_emo --use_asr --lora_r 8 --prune "$PRUNE" --fix_lambda_emo 0.5 --fix_lambda_asr 0.5

echo "已生成 $OUT，共 $(wc -l < "$OUT") 个作业。数组范围用 1-$(wc -l < "$OUT")"
