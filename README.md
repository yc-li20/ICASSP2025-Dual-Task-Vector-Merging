# Prune, Merge, and Detect: Adaptive Dual Task Vector Merging for Alzheimer's Disease Detection

**研究计划与投稿分工（ICASSP 2027 → TASLP）**

版本日期：2026-08-21 ｜ 关键截稿：**ICASSP 2027 全文 2026-09-16 (UTC-12)**，会议 2027-05-16~21 多伦多

---

## 0. 一句话定位

用 **task vector merging（任务算术）** 把「情感韵律知识」和「ASR 语义知识」以**分层、可学习权重 λ(l)** 的方式注入冻结的 WavLM base，避开微调的灾难性遗忘与梯度干扰；再叠加**层剪枝 + LoRA**，在小规模 AD 数据上实现高效、可解释的 AD 检测。

核心贡献（写进 abstract 的三点）：
1. 首次将 dual task vector merging 引入 AD 语音检测，用冻结底座 + 独立任务向量根本性规避灾难性遗忘。
2. 提出**分层自适应权重 λ(l)**，让模型自己学出「每层注入多少韵律/语义」，并带来层级可解释性。
3. **Prune → Merge → LoRA** 的联合框架，在压缩参数的同时保持/提升性能，并在中/英双语上验证。

---

## 1. 方法完善（相对原 slide 的修订）

### 1.1 地基必须先夯实：同源权重校验（Critical）
Task vector 的定义 ΔW = W_finetuned − W_base **只有在两个权重来自同一预训练 checkpoint 时才有物理意义**。

- 待确认：Emo 模型 `tiantiaf/wavlm-large-*` 与 ASR 模型 `patrickvonplaten/wavlm-libri-clean-100h-large` 是否都从 **同一个** `microsoft/wavlm-large` 初始化。
- 若底座不一致：ΔW 会混入预训练差异，merging 不干净。补救：统一以 `microsoft/wavlm-large` 为 W_base 重新对齐，或对确实同源的分支才做相减。
- 论文中必须用一句话明确交代同源性，否则审稿人会直接质疑方法成立性。

### 1.2 合并公式（保留，写清符号）
逐层：
```
W_merged^(l) = W_base^(l) + λ_Emo^(l) · ΔW_Emo^(l) + λ_ASR^(l) · ΔW_ASR^(l)
```
- λ_Emo^(l), λ_ASR^(l)：每层两个标量（或每模块一个），**可学习**，是全框架里唯一在 merge 阶段被更新的参数（极少量）。
- 建议对 λ 加约束/正则：如 λ∈[0,1] 用 sigmoid 参数化；可选 L1 稀疏正则鼓励"某些层根本不需要某个向量"，强化可解释性与剪枝动机。

### 1.3 λ(l) 从"人为指定"改为"学出来再验证"（关键升级）
原 slide 把「浅层 ASR、中层 Emotion、深层协同」写成先验假设。改为：
- **让 λ(l) 端到端学习**，训练后**画出 λ_Emo^(l)、λ_ASR^(l) 随层的分布曲线**。
- 若学到的分布确实呈现「浅层偏语义、中层偏韵律」等规律 → 这才是可写进结论的"可解释性发现"，而非把假设当结论。
- 作为对照，可加一个"固定 λ（人为分层）"的消融，证明自适应优于人为指定。

### 1.4 Prune / Merge / LoRA 的顺序与相互作用
明确 pipeline，并说明剪枝如何改变层索引与 λ 对应关系：
1. **Prune**：基于层冗余（相邻层近线性冗余）或对 AD 任务增益低的层做结构化层剪枝。给出剪枝准则（如相邻层表征 CKA/余弦相似度、或基于 λ 的重要性）。
2. **Merge**：在保留层上注入两个 task vector，学习 λ(l)。
3. **LoRA**：冻结上述一切，仅用 LoRA 低秩增量捕捉 AD 特有的病理信号（异常喘息、停顿等非通用差异）。

### 1.5 需要在文中回应的审稿风险点
- **中文 emotion vector 跨语言借用**：中文无 emotion 模型，用英文 emotion vector。必须补消融验证跨语言正增益（见 3.3）。
- **小数据统计可靠性**：所有结果报 **多随机种子均值 ± 标准差**，主结果做显著性检验（如配对 t / bootstrap）。
- **公平对比**：baseline 与 proposal 使用同样的分类头、同样的训练预算、同样的数据划分。

---

## 2. 实验设计（完整矩阵）

### 2.1 数据集
- 英文：**ADReSS**（AD/non-AD，标准划分）。可提及 ADReSSo 作为扩展。
- 中文：**NCMMSC 2021** 挑战赛数据。

### 2.2 模型 / 底座
- 英文：WavLM-large（主）、wav2vec2.0 XLSR-large（对照底座，验证方法非 WavLM 专属）。
- 中文：wav2vec2.0 XLSR-large；emotion vector 用英文 emotion 模型跨语言迁移。

### 2.3 主实验与消融（每项均多种子）
| 组别 | 设置 | 目的 |
|---|---|---|
| Proposal | Base + Emo Vec + ASR Vec + Prune + LoRA | 完整方法 |
| B0 | Base 直接微调 | 基线下限 |
| B1 | Emotion 模型微调 | 单任务基线 |
| B2 | ASR 模型微调 | 单任务基线 |
| M1 | Base + Emo Vec | 单向量增益 |
| M2 | Base + ASR Vec | 单向量增益 |
| M3 | Base + Emo + ASR（无剪枝、无 LoRA） | 纯 merging 增益 |
| P1 | + 不做剪枝 vs 不同层剪枝比例 | 剪枝消融 |
| L1 | 有/无 LoRA | LoRA 消融 |
| λ1 | 学习 λ vs 固定人为 λ | 自适应消融 |
| C1 | 跨语言 emotion vector 有/无（中文） | 跨语言消融 |

### 2.4 指标
Accuracy、F1、UAR（不平衡更稳）、AUC；效率侧报**可训练参数量、训练时长、显存**（支撑"高效"卖点）。

### 2.5 可视化
- λ_Emo^(l)/λ_ASR^(l) 分层曲线（可解释性核心图）。
- 有/无 vector 时，**各层表征与手工韵律/语义特征（如 eGeMAPS、pause 率、语速）的关联性对比**（如层-特征相关热图 / CKA）。

---

## 3. ICASSP 2027 vs TASLP 分工

原则：ICASSP 是 4 页 + 1 页参考（篇幅紧、重点突出、方法新颖 + 关键消融即可）；TASLP 是期刊长文（要求全面验证、更深分析、更大数据、更完备可解释性）。

### 3.1 ICASSP 2027（现在到 9/16，聚焦"打透一个故事"）
**必做（决定录用）：**
1. 同源权重校验 + 干净的 merging pipeline（1.1）。
2. 英文 ADReSS 上的完整主结果：Proposal vs B0/B1/B2/M1/M2/M3。
3. 核心消融：**学习 λ vs 固定 λ**（λ1）、**有/无 LoRA**（L1）、**剪枝 vs 不剪枝**（P1 的一个代表性设置）。
4. 一张"招牌图"：学到的 **λ(l) 分层曲线**（可解释性），加一张性能主表。
5. 多种子均值±方差（哪怕 3 个种子）。

**若时间允许（加分）：**
- 中文 NCMMSC 的一组主结果（体现双语/跨语言，story 更完整）。
- 层-手工特征关联的 1 张图。

**ICASSP 故事线**：小数据 AD 检测 → 微调有灾难性遗忘/梯度干扰 → 用 dual task vector merging + 自适应 λ 解决 → 更好 + 更省 + 可解释。

### 3.2 TASLP（扩展，录用/被拒后启动）
把 ICASSP 的"点"扩成"面"：
1. **完整消融矩阵**：不同层剪枝比例的系统曲线、每层 λ 稀疏正则的影响、不同秩 LoRA、每模块 vs 每层 λ 的粒度对比。
2. **跨语言深挖**（C1）：中文上跨语言 emotion vector 的系统验证 + 失败分析；可加更多语种/数据集（ADReSSo、DementiaBank 等）。
3. **对照底座**：WavLM 与 wav2vec2 XLSR 双底座，证明方法普适。
4. **深入可解释性**：层-手工特征关联全套、探针实验（probing）、λ 与临床特征（apathy/dysprosody 评分）的相关分析——把开篇的病理假设闭环。
5. **与更多 merging/PEFT 方法对比**：Task Arithmetic、TIES-Merging、DARE、AdapterFusion、全参微调、纯 LoRA 等。
6. **理论/机理分析**：为何 merging 能规避灾难性遗忘（梯度隔离视角）、层冗余的定量刻画。
7. **鲁棒性**：噪声、跨语料泛化、小样本极限。

### 3.3 分工速查
| 维度 | ICASSP 2027 | TASLP |
|---|---|---|
| 数据 | ADReSS（+可选 NCMMSC） | + NCMMSC 全量、ADReSSo/DementiaBank 等 |
| 底座 | WavLM-large | + wav2vec2 XLSR 双底座 |
| 消融 | λ学习/LoRA/剪枝各一个代表设置 | 全比例、全粒度系统消融 |
| 可解释性 | λ 分层曲线 1 张招牌图 | 层-特征关联全套 + probing + 临床相关 |
| 对比方法 | 单/双向量 + 微调基线 | + TIES/DARE/AdapterFusion 等 SOTA merging |
| 跨语言 | 可选一组结果 | 系统验证 + 失败分析 |
| 理论 | 简述 motivation | 机理与冗余定量分析 |

---

## 4. 到 9/16 的时间线（约 4 周）

- **W1（8/21–8/27）**：确认同源权重、跑通 merging pipeline；ADReSS 数据/划分/分类头就位；实现可学习 λ。
- **W2（8/28–9/3）**：主结果（Proposal + 全部 baseline/单双向量）；接入 LoRA 与剪枝。
- **W3（9/4–9/10）**：核心消融（λ 学习/固定、LoRA 有无、剪枝）；多种子；λ 分层曲线图。
- **W4（9/11–9/16）**：写作（IEEE 双栏 4+1 页）、补图、内部审读、留 1–2 天 buffer 提交。

**风险缓冲**：若同源校验或某模型权重出问题，优先保证「英文 ADReSS + 双向量 merging + 自适应 λ + LoRA」这条最小可发表路径，中文与剪枝的复杂消融可降级为 ICASSP 的加分项或直接留给 TASLP。

---

## 5. 待你确认/我可继续做的事
1. 三个模型（Base/Emo/ASR）的具体 checkpoint 同源性——需要联网核对模型卡。
2. 是否要我把本计划的 Introduction + Method 直接扩写成 ICASSP 论文 LaTeX 初稿。
3. 中文 NCMMSC 结果是否力争进 ICASSP（影响 W1–W3 排期）。
