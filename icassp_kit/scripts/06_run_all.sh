#!/usr/bin/env bash
# 步骤6：一键跑完 ICASSP 需要的全部实验（proposal + baselines + 消融），3 个种子。
# 用法： bash scripts/06_run_all.sh
set -e
source .venv/bin/activate

BASE=microsoft/wavlm-large
CSV=data/adress.csv
TV=ckpt/task_vectors.pt
PRUNE="0,2,4,6,8,10,12,14,16,18,20,22"   # 保留偶数层的示例剪枝方案（原24层->12层）

run () {  # $1=名字 其余=参数
  name=$1; shift
  for s in 0 1 2; do
    echo "=== $name seed$s ==="
    python scripts/05_train_ad.py --csv $CSV --base $BASE --task_vectors $TV \
      --seed $s --out runs/${name}_s${s} "$@"
  done
}

# --- Proposal（完整方法）---
run proposal --use_emo --use_asr --lora_r 8 --prune "$PRUNE" --learn_lambda

# --- 基线：只有 base（不注入向量，不剪枝，加 LoRA 才能训） ---
run base_only --lora_r 8 --learn_lambda

# --- 单向量消融 ---
run emo_only --use_emo --lora_r 8 --prune "$PRUNE" --learn_lambda
run asr_only --use_asr --lora_r 8 --prune "$PRUNE" --learn_lambda

# --- 纯 merging（双向量，不剪枝、不 LoRA、λ 学习）---
run merge_noprune_nolora --use_emo --use_asr --learn_lambda

# --- 剪枝消融：不剪枝 vs 剪枝 ---
run proposal_noprune --use_emo --use_asr --lora_r 8 --learn_lambda

# --- LoRA 消融：有无 LoRA ---
run proposal_nolora --use_emo --use_asr --prune "$PRUNE" --learn_lambda

# --- λ 消融：固定人为 λ（浅ASR/中Emo 的粗略设定用统一0.5近似；如需分层可改脚本）---
run fixed_lambda --use_emo --use_asr --lora_r 8 --prune "$PRUNE" \
    --fix_lambda_emo 0.5 --fix_lambda_asr 0.5

echo "==> 全部完成。汇总： python scripts/07_collect.py"
