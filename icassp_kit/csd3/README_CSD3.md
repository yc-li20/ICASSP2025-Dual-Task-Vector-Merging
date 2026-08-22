# 在 CSD3 上跑本课题（照做即可，无需思考）

针对 CSD3 / Wilkes3(A100)。账户：调试 `MASCOLO-SL3-GPU`，正式 `MASCOLO-SL2-GPU`。
核心规律（来自你的 GPU 指南）：**登录节点(login-q-*)有网没 GPU，用来装环境+下模型；GPU 节点(gpu-q-*)有 A100 没外网，用来跑训练。**

> 三种"在哪跑"的标记：
> 【登录】= 在登录节点直接敲；【sbatch】= 提交作业到 GPU 节点；【sintr】= 交互式进 GPU 节点手动跑。

---

## 0. 一次性准备

### 0.1【登录】放代码 + 设路径
```bash
mkdir -p ~/rds/hpc-work/vector_merging
cd ~/rds/hpc-work/vector_merging
# 把本 kit 的 scripts/ 和 csd3/ 两个目录拷进来（scp 或 git）
```
先看一眼 `csd3/env.sh`，确认里面 `PROJ`、数据路径、账户对（默认已按你的情况填好）。以后每次开工：
```bash
cd ~/rds/hpc-work/vector_merging
source csd3/env.sh
```

### 0.2【登录】建环境、装依赖（有网，在登录节点）
```bash
bash csd3/00_setup_csd3.sh
```
**成功标志**：结尾提示完成；(这里 `cuda.is_available()` 是 False 正常，因为登录节点没 GPU)。

### 0.3【登录】预下载模型到缓存（关键！计算节点没网）
```bash
bash csd3/01_prefetch.sh
```
**成功标志**：打印"全部模型已缓存到 …/hf_cache"。

### 0.4 放数据
把数据放到 `csd3/env.sh` 里写的路径：
- `~/rds/hpc-work/datasets/RAVDESS`（免申请，先下这个跑通）
- `~/rds/hpc-work/datasets/IEMOCAP_full_release`（申请中，到了再放）
- `~/rds/hpc-work/datasets/ADReSS-IS2020-data`（主任务，必须）

---

## 1. 造情感源

### 1.1【sbatch】先用 RAVDESS 跑通
```bash
sbatch csd3/sub_emotion.sh ravdess
squeue -u $USER          # 看排队/运行状态
tail -f logs/emo_src_*.out   # 看日志
```
**成功标志**：日志出现"情感源已训好 -> ckpt/emo_wavlm"。

### 1.2【sbatch】IEMOCAP 到货后训正式版
```bash
sbatch csd3/sub_emotion.sh iemocap
```
**成功标志**：验证 UAR 约 0.60–0.70。

---

## 2.【sbatch】提取 task vectors + 校验
```bash
sbatch csd3/sub_extract.sh
tail -f logs/extract_tv_*.out
```
**成功标志**：日志里 Emotion 和 ASR 都是 `✅ task vector 有效`。出现 `❌` 就停下发我。

---

## 3. AD 主任务

### 3.1【登录】整理 ADReSS 数据（CPU 任务，登录节点即可）
```bash
source csd3/env.sh && conda activate $CONDA_ENV
python scripts/01_prep_data.py --dataset adress --audio_dir "$ADRESS_DIR" --out "$DATA_ROOT/adress.csv"
```
**成功标志**：打印 train/test 条数（约 108/48）。

### 3.2【sintr】先手动单跑 proposal，确认收敛
```bash
sintr -t 1:0:0 -N1 -n1 -p ampere -A MASCOLO-SL3-GPU --gres=gpu:1 --qos=INTR
# 进去后(提示符变 gpu-q-x)：
source csd3/env.sh && conda activate $CONDA_ENV && export HF_HUB_OFFLINE=1
python scripts/05_train_ad.py --csv "$DATA_ROOT/adress.csv" --base microsoft/wavlm-large \
  --task_vectors ckpt/task_vectors.pt --use_emo --use_asr --lora_r 8 \
  --prune "0,2,4,6,8,10,12,14,16,18,20,22" --learn_lambda --seed 0 --out runs/proposal_s0
exit    # 测完退出交互节点，别占着
```
**成功标志**：逐 epoch 打印，test acc 上升到 0.75+。显存不够就把 `--bs` 改 2。

### 3.3【sbatch】作业数组跑完整个矩阵（8 实验 × 3 种子 = 24 个作业并行）
```bash
bash csd3/gen_exp_list.sh          # 生成清单，确认它说"共 24 个作业"
sbatch csd3/sub_ad_array.sh        # 调试队列(SL3)投满
squeue -u $USER                    # 看 24 个作业状态
```
最终要稳定不被抢占，改用 SL2：
```bash
sbatch --account=MASCOLO-SL2-GPU csd3/sub_ad_array.sh
```
**成功标志**：`runs/` 下每个实验都有 `_s0 _s1 _s2` 三份，各含 `result.json`。

---

## 4.【登录】出表出图
```bash
source csd3/env.sh && conda activate $CONDA_ENV
python scripts/07_collect_and_plot.py
```
产出 `results_summary.csv`（主结果表）和 `fig_lambda.pdf`（λ 招牌图）。
核对三条卖点：proposal > base/emo/asr；proposal > fixed_lambda；proposal 剪枝后参数更少但不掉点。

---

## 常用 SLURM 速查
```bash
squeue -u $USER              # 我的作业
scancel <jobid>             # 取消作业
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS   # 作业资源用量
mybalance                   # 剩余 GPU 额度
tail -f logs/<名字>_*.out    # 实时看日志
```

## 卡住就停，把这些发我
- 任何"成功标志"没出现 / task vector 出现 ❌ / proposal 不收敛 / 显存爆
- 作业一直 PENDING（可能是 SL3 被抢占排队，可换 SL2）
- `module load rhel8/default-amp` 报错（你们集群的 ampere base module 名可能不同，把 `module avail` 结果发我）

## 只做 ICASSP 该做的，其余留 TASLP
详见《研究计划_ICASSP27_TASLP.md》。ICASSP：英文 ADReSS 全套 + λ 曲线 + 三组核心消融。
