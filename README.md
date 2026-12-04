# Dual Task Vector Merging for Alzheimer's Disease Detection

Code for *Dual Task Vector Merging: Leveraging Emotion and ASR Knowledge for Low-Resource Alzheimer's Disease Detection* (ICASSP 2027).

A frozen wav2vec 2.0 encoder is adapted by adding two task vectors, one from a speech emotion model and one from an ASR model, to its transformer weights:

```
W_l = W_l^base + λ_emo,l · ΔW_emo,l + λ_asr,l · ΔW_asr,l
```

Only the two coefficients per layer and a linear head are trained (about 2.1K parameters).

| Role | Checkpoint |
|---|---|
| Base encoder | `facebook/wav2vec2-large-robust` |
| Emotion source | `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim` |
| ASR source | `facebook/wav2vec2-large-robust-ft-libri-960h` |

## Setup

```bash
pip install torch "transformers>=4.44,<5" scikit-learn pandas librosa soundfile matplotlib
```

ADReSS, ADReSSo and PROCESS are obtained from their organisers.

## Usage

```bash
# 1. manifests (16 kHz audio is written to $WAV16K_ROOT, default data/wav16k)
python scripts/01_prep_data.py --dataset adress  --audio_dir /path/to/ADReSS  --out data/adress.csv
python scripts/01_prep_data.py --dataset adresso --audio_dir /path/to/ADReSSo --out data/adresso.csv
python scripts/01_prep_data.py --dataset process --audio_dir /path/to/PROCESS --out data/process.csv

# 2. task vectors
python scripts/02_extract_task_vectors.py \
    --base facebook/wav2vec2-large-robust \
    --emo audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim \
    --asr facebook/wav2vec2-large-robust-ft-libri-960h \
    --out task_vectors.pt

# 3. one run (dual merging, seed 0, test fold 0)
python scripts/03_train_ad.py --csv data/adress.csv --base facebook/wav2vec2-large-robust \
    --task_vectors task_vectors.pt --use_emo --use_asr --learn_lambda \
    --seed 0 --test_fold 0 --out results/runs/adress_merge_dual_s0_f0

# 4. summary table and lambda plot
python scripts/04_collect_and_plot.py --runs results/runs --out results
```

Main options of `03_train_ad.py`:

| Option | Meaning |
|---|---|
| `--use_emo`, `--use_asr` | which task vectors to add |
| `--learn_lambda` | train the coefficients (otherwise fixed by `--fix_lambda_emo/asr`, default 0.5) |
| `--lora_r 8` | add LoRA to the same projections |
| `--prune 0,3,4,...` | indices of the layers to keep |
| `--full_ft` | full fine-tuning baseline, no task vectors |
| `--n_train_spk N` | low-resource setting with N class-balanced training speakers |

## SLURM

Edit `slurm/env.sh`, then from the repository root:

```bash
sbatch slurm/sub_extract.sh
bash slurm/gen_exp_list.sh adress
sbatch --array=1-$(wc -l < slurm/exp_list_adress.txt) --export=ALL,DSET=adress slurm/sub_ad_array.sh
```

Other lists: `adresso`, `process`, and `lowres` (submit with `DSET=adress` or `DSET=adresso` and `LIST=lowres`).

## Files

```
scripts/01_prep_data.py            manifests for ADReSS, ADReSSo, PROCESS
scripts/02_extract_task_vectors.py task vectors relative to the base encoder
scripts/03_train_ad.py             training and speaker-level evaluation on one fold
scripts/04_collect_and_plot.py     result table and lambda plot
scripts/model_merge.py             merged linear layers and classifier
slurm/                             job scripts
```


## You may kindly cite
```
@article{li2026dual,
  title={Dual Task Vector Merging: Leveraging Emotion and ASR Knowledge for Low-Resource Alzheimer's Disease Detection},
  author={Li, Yuan-Chao and Liu, Yin-Long and He, Liu and Liu, Sizhe and Deng, Ji-Xuan and Zhang, Yin and Ling, Zhen-Hua and Yuan, Jiahong},
  journal={arXiv preprint arXiv:2610.24870},
  year={2026}
}
```
