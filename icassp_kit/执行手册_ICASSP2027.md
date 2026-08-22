# ICASSP 2027 投稿执行手册（照做即可，无需思考）

**课题**：Prune, Merge, and Detect: Adaptive Dual Task Vector Merging for AD Detection
**硬截稿**：2026-09-16（UTC-12，约相当于北京时间 9-17 傍晚）。**留 2 天缓冲，目标 9-14 完成实验、9-15 定稿。**
**你需要**：一台带 GPU（≥24G 显存最好，如 A100/A6000/3090/4090）、能联网访问 HuggingFace 的机器。

> 用法：从上往下，一条命令一条命令地执行。每一步都有【做什么】【命令】【看到什么算成功】。
> 所有脚本都在同目录 `scripts/` 下。遇到报错先看该步"成功标志"，不对就停下把报错发我。

---

## 阶段 A：准备（第 1 天）

### A1. 放置文件
把本文件夹（含 `scripts/`）整个拷到 GPU 机器上，进入该目录：
```bash
cd icassp_kit
```

### A2. 装环境（一次性）
```bash
bash scripts/00_setup.sh
```
**成功标志**：最后打印 `OK: wavlm-large 可访问, 层数 = 24  hidden = 1024`。
以后每次新开终端，先运行：`source .venv/bin/activate`

### A3. 申请数据（今天就发，别等）
- **IEMOCAP**（英文情感源，正式版要用）：去 USC SAIL 官网填学术申请表，用你剑桥邮箱发。批下来通常几天。
- **ADReSS**（AD 主任务）：InterSpeech 2020 ADReSS Challenge 数据，DementiaBank 注册后可取（学术用途）。同样今天申请。
- **RAVDESS**（免申请，先拿来跑通流程）：直接从 Zenodo 下载 `Audio_Speech_Actors_01-24.zip`，解压到 `/data/RAVDESS`。

> 数据没到齐也能推进：先用 RAVDESS 情感 + 等 ADReSS。ADReSS 是主任务，必须拿到；实在卡住立刻告诉我，走备选（ADReSSo 等）。

---

## 阶段 B：造情感源 + 提取 task vectors（第 2–4 天）

### B1. 先用 RAVDESS 跑通（IEMOCAP 到之前的占位）
```bash
python scripts/01_prep_data.py --dataset ravdess --audio_dir /data/RAVDESS --out data/emotion_ravdess.csv
python scripts/02_train_emotion.py --csv data/emotion_ravdess.csv --base microsoft/wavlm-large --out ckpt/emo_wavlm --epochs 10
```
**成功标志**：训练跑完，打印"最佳验证"里有 acc/uar，`ckpt/emo_wavlm` 目录里有 `model.safetensors`。

### B2. IEMOCAP 到货后，换成正式情感源（覆盖上面）
```bash
python scripts/01_prep_data.py --dataset iemocap --audio_dir /data/IEMOCAP_full_release --out data/emotion_iemocap.csv
python scripts/02_train_emotion.py --csv data/emotion_iemocap.csv --base microsoft/wavlm-large --out ckpt/emo_wavlm --epochs 12
```
**成功标志**：IEMOCAP 4 类验证 UAR 大致在 0.60–0.70 区间（低于 0.55 发我看）。

### B3. 提取 task vectors（情感 + ASR），并自动校验主干
```bash
python scripts/03_extract_task_vectors.py \
  --base microsoft/wavlm-large \
  --emo ckpt/emo_wavlm \
  --asr patrickvonplaten/wavlm-libri-clean-100h-large \
  --out ckpt/task_vectors.pt
```
**成功标志**：打印里 Emotion 和 ASR 都是 `✅ task vector 有效`。
若出现 `❌`：停下发我（说明该源主干没动，需换 checkpoint）。

---

## 阶段 C：AD 主任务 + 全部实验（第 5–9 天）

### C1. 处理 ADReSS 数据
```bash
python scripts/01_prep_data.py --dataset adress --audio_dir /data/ADReSS-IS2020-data --out data/adress.csv
```
**成功标志**：打印 `train ... test ...` 的条数（ADReSS train 108、test 48 左右）。

### C2. 先单跑 proposal，确认能收敛
```bash
python scripts/05_train_ad.py --csv data/adress.csv --base microsoft/wavlm-large \
  --task_vectors ckpt/task_vectors.pt --use_emo --use_asr --lora_r 8 \
  --prune "0,2,4,6,8,10,12,14,16,18,20,22" --learn_lambda --seed 0 --out runs/proposal_s0
```
**成功标志**：逐 epoch 打印 acc/f1/uar/auc，test acc 随训练上升（ADReSS 上到 0.75+ 就正常）。
> 若显存不够：把 `--bs` 调到 2，脚本里可加梯度累积；或把 `max_length` 减小（改 05 脚本里 15→10 秒）。

### C3. 一键跑完整个实验矩阵（3 种子）
```bash
bash scripts/06_run_all.sh
```
这会跑：proposal / base_only / emo_only / asr_only / 纯merging / 不剪枝 / 不LoRA / 固定λ，各 3 个种子。
**成功标志**：`runs/` 下每个实验都有 `*_s0 *_s1 *_s2` 三个目录，各含 `result.json`。
> 这步最耗时（十几个训练 × 各十几分钟）。可以挂 `nohup bash scripts/06_run_all.sh > run.log 2>&1 &` 后台跑，`tail -f run.log` 看进度。

### C4.（可选加分）中文 NCMMSC
时间够就做：把 base 换成你的中文 wav2vec2-XLSR，情感向量复用英文（跨语言），重复 B3+C 流程。时间不够就留给 TASLP。

---

## 阶段 D：出图出表（第 10 天）

```bash
python scripts/07_collect_and_plot.py
```
**产出**：
- `results_summary.csv`：主结果表（每个实验 acc/f1/uar/auc 的 均值±标准差）——直接做成论文 Table。
- `fig_lambda.pdf`：λ(l) 分层曲线——论文招牌图（可解释性）。

看结果时确认三件事（这就是论文的三个卖点）：
1. **proposal > base_only、> emo_only、> asr_only** → 双向量有用。
2. **proposal > fixed_lambda** → 自适应 λ 比人为设定好。
3. **proposal ≥ proposal_noprune 但可训练参数更少** → 剪枝省参且不掉点。
若某条不成立，发我，我们调（剪枝比例/λ正则/LoRA秩）。

---

## 阶段 E：写作与提交（第 11–14 天）

### E1. 拿 IEEE 模板
ICASSP 用 IEEE 会议双栏模板，**正文 4 页 + 参考文献不限（第 5 页起）**。Overleaf 搜 "IEEE Conference Template" 或用官方 CFP 给的模板。

### E2. 按这个骨架写（内容我可帮你扩写成初稿）
1. **Abstract**：小数据 AD 检测 + 微调有灾难性遗忘 → 提出自适应双 task vector merging + 剪枝 + LoRA → 更好/更省/可解释。
2. **Introduction**：AD 语音检测背景、apathy/dysprosody 与情感/语义的关联、微调痛点、贡献三点。
3. **Method**：合并公式 `W=W0+λ_Emo·ΔW_Emo+λ_ASR·ΔW_ASR`、可学习 λ、剪枝、LoRA、冻结底座避免灾难性遗忘。
4. **Experiments**：数据(ADReSS)、setup、主表(results_summary.csv)、消融、λ 曲线图。
5. **Conclusion**。

### E3. 提交
- 在 ICASSP 2027 提交系统（CMT/官网入口）建投稿，选合适 track（Speech Processing / ML for signal processing 下的 health 相关）。
- 上传 PDF，检查匿名、页数、格式；填作者信息。
- **9-15 前提交完**，别卡最后一天。

---

## 记住的默认值（不确定时照抄）
- base：`microsoft/wavlm-large`
- 情感源：`ckpt/emo_wavlm`（自训，IEMOCAP）
- ASR 源：`patrickvonplaten/wavlm-libri-clean-100h-large`
- 剪枝：保留偶数层 `0,2,...,22`（24→12 层）
- LoRA 秩：8；λ：学习；种子：0,1,2

## 卡住就停，把这些发我
- 任何一步的"成功标志"没出现
- task vector 校验出现 ❌
- proposal 不收敛 / 显存爆 / 结果不符合 D 的三条

## ICASSP 只做这些，其余留 TASLP
**ICASSP 做**：英文 ADReSS 全套 + λ曲线 + 三组核心消融（λ/LoRA/剪枝）。
**留给 TASLP**：中文全量、双底座(WavLM+XLSR)、全比例剪枝系统消融、跨语言深挖、与 TIES/DARE 等 merging 方法对比、层-手工特征关联全套 + 临床相关分析、机理分析。
（详见同文件夹《研究计划_ICASSP27_TASLP.md》）
