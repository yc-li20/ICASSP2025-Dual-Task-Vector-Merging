#!/usr/bin/env bash
# CSD3 公共环境变量。所有脚本开头都会 source 它。按需改这里，别处不用动。

# --- 账户：调试用 SL3(免费/可抢占)，正式用 SL2(优先/不被抢) ---
export ACC_DEBUG="MASCOLO-SL3-GPU"
export ACC_FINAL="MASCOLO-SL2-GPU"

# --- 项目根目录（放代码/数据/输出，用 rds 快速空间，别放 home）---
export PROJ="$HOME/rds/hpc-work/vector_merging"

# --- conda 环境名 ---
export CONDA_ENV="env_vecmerge"

# --- HuggingFace 缓存放到 rds（模型很大，别塞满 home 配额）---
export HF_HOME="$HOME/rds/hpc-work/hf_cache"
export HF_HUB_ENABLE_HF_TRANSFER=0

# --- 数据路径 ---
export DATA_ROOT="$PROJ/data"
export RAVDESS_DIR="$HOME/rds/hpc-work/datasets/RAVDESS"
export IEMOCAP_DIR="$HOME/rds/hpc-work/datasets/IEMOCAP"          # 那堆扁平 wav 所在文件夹
export IEMOCAP_LABEL="$HOME/rds/hpc-work/datasets/IEMOCAP/emo_name_trans.txt"  # 标签文件
export ADRESS_DIR="$HOME/rds/hpc-work/datasets/ADReSS-IS2020-data"

mkdir -p "$HF_HOME" "$DATA_ROOT" "$PROJ/logs" "$PROJ/ckpt" "$PROJ/runs"
