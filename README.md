# 在 CSD3 上跑本课题（照做即可，无需思考）

针对 CSD3 / Wilkes3(A100)。账户：调试 `MASCOLO-SL3-GPU`，正式 `MASCOLO-SL2-GPU`。
核心规律（来自你的 GPU 指南）：**登录节点(login-q-*)有网没 GPU，用来装环境+下模型；GPU 节点(gpu-q-*)有 A100 没外网，用来跑训练。**

> 三种"在哪跑"的标记：
> 【登录】= 在登录节点直接敲；【sbatch】= 提交作业到 GPU 节点；【sintr】= 交互式进 GPU 节点手动跑。

### 存放原则（大的能重算→rds，小的珍贵→home）
| 类型 | 放哪 | 变量 |
|---|---|---|
| 代码 | `~/projects/vector-merging/` | `$CODE` |
| SLURM 日志 | `~/projects/vector-merging/outputs/` | `$LOGDIR` |
| 最终表/图 + 每个 run 小结果 | `~/projects/vector-merging/results/` | `$RESULTS` |
| HF 模型缓存(GB) | `~/rds/hpc-work/hf_cache/` | `$HF_HOME` |
| checkpoint / task_vectors(GB) | `~/rds/hpc-work/outputs/` | `$OUTPUTS` |
| 重采样音频/特征等中间 | `~/rds/hpc-work/cache/` | `$CACHE` |
| 原始数据集 | `~/rds/hpc-work/datasets/` | — |

这些路径都在 `csd3/env.sh` 里，`source` 它时会自动建好目录。要改只改那一个文件。

---

## 0. 一次性准备

### 0.1【登录】放代码 + 设路径
```bash
mkdir -p ~/projects/vector-merging
cd ~/projects/vector-merging
# 把本 kit 的 scripts/ 和 csd3/ 两个目录拷进来（scp 或 git）
```
以后每次开工，先进代码目录并载入变量（也会自动创建 rds 侧的输出/缓存目录）：
```bash
cd ~/projects/vector-merging
source csd3/env.sh
```
数据集放 rds：把 IEMOCAP、ADReSS 放到 `~/rds/hpc-work/datasets/` 下，或改 `env.sh` 里对应路径。

### 0.2【登录】建环境、装依赖（有网，在登录节点，逐条复制粘贴）
```bash
source csd3/env.sh          # 载入路径/环境名等变量
source ~/.bashrc 2>/dev/null || true

# 建 conda 环境（Python 3.10）
conda create -y -n "$CONDA_ENV" python=3.10
conda activate "$CONDA_ENV"

# 系统依赖 ffmpeg 用 conda
conda install -y -c conda-forge ffmpeg

# GPU 版 torch：CUDA 12.1（A100 可用）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 其余 Python 库
pip install "transformers>=4.44" "peft>=0.11" datasets soundfile librosa \
            scikit-learn pandas numpy matplotlib seaborn tqdm accelerate
```
**成功标志**：每条无报错跑完（warning 无所谓）。这里 `cuda.is_available()` 是 False 正常——登录节点没 GPU。

### 0.3【登录】预下载模型到缓存（关键！计算节点没网，必须先在登录节点下好）
```bash
source csd3/env.sh && conda activate "$CONDA_ENV"
python - <<'PY'
import os
from transformers import AutoModel, AutoFeatureExtractor, AutoModelForCTC
for name, kind in [("microsoft/wavlm-large","base"),
                   ("patrickvonplaten/wavlm-libri-clean-100h-large","ctc")]:
    print("下载", name)
    AutoFeatureExtractor.from_pretrained(name)
    (AutoModelForCTC if kind=="ctc" else AutoModel).from_pretrained(name)
print("全部模型已缓存到", os.environ.get("HF_HOME"))
PY
```
**成功标志**：打印"全部模型已缓存到 …/hf_cache"。（情感源是你自己在集群训的，不用下。）

### 0.4 放数据（你已有 IEMOCAP + ADReSS，不需要 RAVDESS）
把数据放好，并让 `csd3/env.sh` 里的路径指向它们：
- **IEMOCAP**：那堆扁平 wav（5531 个）+ 标签文件 `emo_name_trans.txt` 放同一文件夹。
  - `IEMOCAP_DIR` = wav 文件夹；`IEMOCAP_LABEL` = 该文件夹里的 `emo_name_trans.txt`。
- **ADReSS**：官方原版，`ADRESS_DIR` 指向**含 train/ 和 test/ 的那层**。脚本默认用
  `Normalised_audio-chunks/{cc,cd}`（一人多段）。

---

## 1.【sbatch】造情感源（IEMOCAP）
```bash
sbatch csd3/sub_emotion.sh iemocap
squeue -u $USER                  # 看排队/运行状态
tail -f outputs/emo_src_*.out    # 看日志（日志在 $CODE/outputs）
```
> 所有 sbatch 都在代码目录提交：先 `cd ~/projects/vector-merging`，日志才落到 `outputs/`。

它会先整理数据（读 `emo_name_trans.txt`，映射 4 类 ang/hap/neu/sad，按说话人分 fold），再全参微调。
**成功标志**：数据整理打印标签分布（ang/hap/neu/sad 各多少条 + 10 个说话人）；训练结束验证 UAR 约 0.60–0.70。低于 0.55 发我。

---

## 2.【sbatch】提取 task vectors + 校验
```bash
cd ~/projects/vector-merging
sbatch csd3/sub_extract.sh
tail -f outputs/extract_tv_*.out
```
**成功标志**：日志里 Emotion 和 ASR 都是 `✅ task vector 有效`。出现 `❌` 就停下发我。

---

## 3. AD 主任务

### 3.1【登录】整理 ADReSS 数据（默认用 chunks，CPU 任务，登录节点即可）
```bash
cd ~/projects/vector-merging
source csd3/env.sh && conda activate $CONDA_ENV
python "$CODE/scripts/01_prep_data.py" --dataset adress --audio_dir "$ADRESS_DIR" --out "$DATA_ROOT/adress.csv"
# 想改回整段（不推荐）：加 --source full
```
**成功标志**：打印类似 `train 数千段/约108人, test 数千段/约48人 (source=chunks)`。
说明：chunks 是一人多段的短片段；训练按说话人分 fold、评测按说话人聚合（同一人多段概率取平均），
都由脚本自动处理——防泄漏、可比。

### 3.2【sintr】先手动单跑 proposal，确认收敛
```bash
sintr -t 1:0:0 -N1 -n1 -p ampere -A MASCOLO-SL3-GPU --gres=gpu:1 --qos=INTR
# 进去后(提示符变 gpu-q-x)：
cd ~/projects/vector-merging
source csd3/env.sh && conda activate $CONDA_ENV && export HF_HUB_OFFLINE=1
python "$CODE/scripts/05_train_ad.py" --csv "$DATA_ROOT/adress.csv" --base microsoft/wavlm-large \
  --task_vectors "$OUTPUTS/task_vectors.pt" --use_emo --use_asr --lora_r 8 \
  --prune "0,2,4,6,8,10,12,14,16,18,20,22" --learn_lambda --seed 0 --out "$RESULTS/runs/proposal_s0"
exit    # 测完退出交互节点，别占着
```
**成功标志**：逐 epoch 打印 `[spk] acc=... (chunk acc=...)`，说话人级 acc 上升到 0.75+。
（报告用的是说话人级指标；括号里的 chunk acc 只是参考。）显存不够就把 `--bs` 改 2。

### 3.3【sbatch】作业数组跑完整个矩阵（8 实验 × 3 种子 = 24 个作业并行）
```bash
cd ~/projects/vector-merging
bash csd3/gen_exp_list.sh          # 生成清单，确认它说"共 24 个作业"
sbatch csd3/sub_ad_array.sh        # 调试队列(SL3)投满
squeue -u $USER                    # 看 24 个作业状态
```
最终要稳定不被抢占，改用 SL2：
```bash
sbatch --account=MASCOLO-SL2-GPU csd3/sub_ad_array.sh
```
**成功标志**：`$RESULTS/runs/`（即 `results/runs/`）下每个实验都有 `_s0 _s1 _s2` 三份，各含 `result.json`。

---

## 4.【登录】出表出图
```bash
cd ~/projects/vector-merging
source csd3/env.sh && conda activate $CONDA_ENV
python "$CODE/scripts/07_collect_and_plot.py"
```
产出到 `$RESULTS`（即 `results/`）：`results_summary.csv`（主结果表，acc/f1/uar/auc 均值±标准差，直接做论文 Table）
和 `fig_lambda.pdf`（λ(l) 分层曲线，论文招牌图）。这两个小而珍贵的文件在 home，有备份。
核对三条卖点（这就是论文的三个卖点，某条不成立就发我调剪枝比例/λ正则/LoRA 秩）：
1. **proposal > base_only / emo_only / asr_only** → 双向量有用。
2. **proposal > fixed_lambda** → 自适应 λ 比人为设定好。
3. **proposal ≥ proposal_noprune 但可训练参数更少** → 剪枝省参且不掉点。

---

## 5. 写作与提交（第 11–14 天）

### 5.1 拿 IEEE 模板
ICASSP 用 IEEE 会议双栏模板，**正文 4 页 + 参考文献不限（第 5 页起）**。Overleaf 搜 "IEEE Conference Template" 或用官方 CFP 的模板。

### 5.2 论文骨架（内容我可帮你扩写成初稿）
1. **Abstract**：小数据 AD 检测 + 微调有灾难性遗忘 → 自适应双 task vector merging + 剪枝 + LoRA → 更好/更省/可解释。
2. **Introduction**：AD 语音检测背景、apathy/dysprosody 与情感/语义的关联、微调痛点、贡献三点。
3. **Method**：合并公式 `W=W0+λ_Emo·ΔW_Emo+λ_ASR·ΔW_ASR`、可学习 λ、剪枝、LoRA、冻结底座避免灾难性遗忘。
4. **Experiments**：数据(ADReSS)、setup、主表、消融、λ 曲线图。
5. **Conclusion**。

### 5.3 提交
- 在 ICASSP 2027 提交系统建投稿，选合适 track（Speech Processing / ML for signal processing 下 health 相关）。
- 上传 PDF，检查匿名、页数(4+参考)、格式；填作者信息。
- **9-15 前提交完，别卡最后一天**（硬截稿 2026-09-16 UTC-12）。

---

## 时间线（约 4 周，对齐 9/16 截稿）
- **W1**：申请/放好数据；建环境+预下载模型；训 IEMOCAP 情感源；提取并校验 task vector。
- **W2**：ADReSS 数据整理；单跑 proposal 确认收敛；跑主结果 + 单双向量。
- **W3**：跑完整个消融矩阵(作业数组)；多种子；出主表 + λ 曲线。
- **W4**：套 IEEE 模板写作、补图、内审，留 1–2 天 buffer 提交。
- **风险缓冲**：若某源出问题，保底路径＝英文 ADReSS + 双向量 + 自适应 λ + LoRA；中文/复杂消融降级为加分项或留 TASLP。

## 记住的默认值（不确定时照抄）
- base：`microsoft/wavlm-large`
- 情感源：`ckpt/emo_wavlm`（自训，IEMOCAP）
- ASR 源：`patrickvonplaten/wavlm-libri-clean-100h-large`
- 剪枝：保留偶数层 `0,2,...,22`（24→12 层）；LoRA 秩：8；λ：学习；种子：0,1,2
- ADReSS：chunks + 说话人级聚合；账户：调试 SL3 / 正式 SL2

## 只做 ICASSP 该做的，其余留 TASLP
- **ICASSP 做**：英文 ADReSS 全套 + λ 曲线 + 三组核心消融（λ/LoRA/剪枝）。
- **留给 TASLP**：中文全量、双底座(WavLM+XLSR)、全比例剪枝系统消融、跨语言深挖、与 TIES/DARE 等 merging 对比、层-手工特征关联 + 临床相关分析、机理分析。
- 详见同文件夹《研究计划_ICASSP27_TASLP.md》。

---

## 常用 SLURM 速查
```bash
squeue -u $USER              # 我的作业
scancel <jobid>             # 取消作业
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS   # 作业资源用量
mybalance                   # 剩余 GPU 额度
tail -f outputs/<名字>_*.out # 实时看日志（在 $CODE/outputs）
```

## 卡住就停，把这些发我
- 任何"成功标志"没出现 / task vector 出现 ❌ / proposal 不收敛 / 显存爆
- 作业一直 PENDING（可能是 SL3 被抢占排队，可换 SL2）
- `module load rhel8/default-amp` 报错（你们集群的 ampere base module 名可能不同，把 `module avail` 结果发我）

## 只做 ICASSP 该做的，其余留 TASLP
详见《研究计划_ICASSP27_TASLP.md》。ICASSP：英文 ADReSS 全套 + λ 曲线 + 三组核心消融。

---

# 附录：CSD3 常识速查（整合自 GPU cluster 指南）

## A. 登录 CSD3
- 本地终端**一律用别名**连，不要手打完整地址（手打地址不走连接复用，每次都要 MFA）：
  ```bash
  ssh csd3
  ```
- 别名在 `~/.ssh/config` 里配好（含连接复用，一段时间内少输 MFA）：
  ```
  Host csd3
      HostName login-q-2.hpc.cam.ac.uk
      User yl809
      ControlMaster auto
      ControlPath ~/.ssh/control-%C
      ControlPersist 4h
  ```
- **MFA(TOTP)不可能完全不输**：复用只是"一段时间内免输"。隔几小时、电脑睡过、换过网络后，重新输一次码是正常的，不是出错。

## B. 登录节点 vs GPU 节点（最容易踩的坑）
- **登录节点 `login-q-*`**：有网、**没 GPU**。用来装环境、下模型、传数据、写代码、提交作业。
  - 在这里 `python -c "import torch; print(torch.cuda.is_available())"` **一定是 False，这是正常的**，别被吓到。
- **GPU 节点 `gpu-q-*`**：有 A100(`ampere` 分区)、**没外网**。只有它才 `cuda.is_available() == True`。
  - 作业里必须 `export HF_HUB_OFFLINE=1` 读预下载的缓存（因为没外网）。

## C. 申请交互式 GPU（调试用）
```bash
sintr -t 1:0:0 -N1 -n1 -p ampere -A MASCOLO-SL3-GPU --gres=gpu:1 --qos=INTR
# 进去后(提示符变 gpu-q-x)再激活环境测：
conda activate env_vecmerge
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # 这时才应是 True
exit    # 用完退出，别占着 GPU
```
（`-t 1:0:0` = 1 小时；正式不被抢占用 `MASCOLO-SL2-GPU`。）

## D. 装依赖：conda 与 pip 的分工
一句话原则：**系统级依赖(ffmpeg、cuda 工具链)用 conda；Python 库(尤其新的/AI 类)用 pip。**
- `ffmpeg` 用 `conda install -c conda-forge ffmpeg`（不是 Python 包，conda 装最省心）。
- `torch` 用 pip + 指定 CUDA：`pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121`
  - 加 `--index-url .../cu121` 是把"装 CUDA 12.1 版"钉死、更可靠（不加有时也能装到 GPU 版，但靠 PyPI 默认值的运气）。A100 上 CUDA 12.1 可用。
- 顺序：先 `conda activate` 到项目环境（别装进 base）→ 先 conda 装 ffmpeg → 再 pip 装 torch → 再 pip 装其余。
- 装完**在 GPU 节点**验证：`python -c "import torch; print(torch.cuda.is_available())"` 要 True。
- （以上 00_setup_csd3.sh 已按此写好，手动装时照这个原则即可。）

## E. 一句话记牢
- 连：`ssh csd3`（别名，不手打地址）。
- 装/下：在**登录节点**。
- 跑：提交到 **GPU 节点**（sbatch / sintr）。
- 登录节点 cuda 是 False = 正常；要 True 得进 GPU 节点。
