#!/usr/bin/env bash
# CSD3 公共环境变量。所有脚本都 source 它。按需只改这一个文件。
# 存放原则：大的/能重算的 -> rds；小的/珍贵的 -> home(projects,有备份)。

# --- 账户：调试 SL3(免费/可抢占)，正式 SL2(优先/不被抢) ---
export ACC_DEBUG="MASCOLO-SL3-GPU"
export ACC_FINAL="MASCOLO-SL2-GPU"
export CONDA_ENV="env_vecmerge"

# --- 代码：珍贵，放 home/projects ---
export CODE="$HOME/projects/vector-merging"

# --- home 侧（小而珍贵，有备份）---
export LOGDIR="$CODE/outputs"      # SLURM 日志 run_<jobid>.out/.err
export RESULTS="$CODE/results"     # 最终表/图 + 每个 run 的小结果(result.json/lambda.pt)

# --- rds 侧（大、能重新生成，放大盘）---
export RDS="$HOME/rds/hpc-work"
export HF_HOME="$RDS/hf_cache"     # HuggingFace 模型缓存(好几个 GB)
export OUTPUTS="$RDS/outputs"      # 模型 checkpoint / task_vectors.pt(几个 GB)
export CACHE="$RDS/cache"          # 预处理中间：重采样音频、特征等
export WAV16K_ROOT="$CACHE/wav16k" # 01_prep_data 重采样输出根目录
export DATA_ROOT="$CACHE"          # csv manifest(小但依赖 cache 音频，放一起)
export HF_HUB_ENABLE_HF_TRANSFER=0

# --- 原始数据集（放 rds/datasets）---
export IEMOCAP_DIR="$RDS/datasets/IEMOCAP"                        # 扁平 wav 文件夹
export IEMOCAP_LABEL="$RDS/datasets/IEMOCAP/emo_name_trans.txt"  # 标签文件
export ADRESS_DIR="$RDS/datasets/ADReSS-IS2020-data"             # 含 train/ test/

mkdir -p "$LOGDIR" "$RESULTS/runs" "$HF_HOME" "$OUTPUTS" "$CACHE" "$WAV16K_ROOT" "$DATA_ROOT"
