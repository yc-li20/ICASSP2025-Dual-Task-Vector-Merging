"""Build a manifest CSV (path, label, speaker) with 16 kHz mono audio.

python scripts/01_prep_data.py --dataset adress  --audio_dir /path/to/ADReSS  --out data/adress.csv
python scripts/01_prep_data.py --dataset adresso --audio_dir /path/to/ADReSSo --out data/adresso.csv
python scripts/01_prep_data.py --dataset process --audio_dir /path/to/PROCESS --out data/process.csv

Resampled audio is written under $WAV16K_ROOT (default: data/wav16k).
"""
import argparse
import csv
import glob
import os

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

SR = 16000
WAV_ROOT = os.environ.get("WAV16K_ROOT", "data/wav16k")


def windows(y, win_s, hop_s):
    n, h = int(win_s * SR), int(hop_s * SR)
    if len(y) <= n:
        return [y]
    return [y[i:i + n] for i in range(0, len(y) - n + 1, h)]


def save(y, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    sf.write(dst, y, SR)
    return dst


def write_manifest(rows, out):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "speaker"])
        w.writerows(rows)
    labels = sorted(set(r[1] for r in rows))
    n_spk = {l: len(set(r[2] for r in rows if r[1] == l)) for l in labels}
    print(f"{out}: {len(rows)} segments, speakers per class {n_spk}")


def prep_adress(audio_dir, out):
    """ADReSS normalised audio chunks from the official train and test sets (pooled)."""
    rows = []
    for split in ("train", "test"):
        for label, sub in (("control", "cc"), ("ad", "cd")):
            d = os.path.join(audio_dir, split, "Normalised_audio-chunks", sub)
            if not os.path.isdir(d):
                d = os.path.join(audio_dir, split, sub)
            for src in sorted(glob.glob(os.path.join(d, "*.wav"))):
                name = os.path.basename(src)
                y, _ = librosa.load(src, sr=SR, mono=True)
                dst = save(y, os.path.join(WAV_ROOT, "adress", split, name))
                rows.append((dst, label, name.split("-")[0]))
    write_manifest(rows, out)


def prep_adresso(audio_dir, out, win_s, hop_s):
    """ADReSSo training set: participant (PAR) segments only, then fixed windows."""
    rows = []
    for sub, label in (("ad", "ad"), ("cn", "hc")):
        adir = os.path.join(audio_dir, "train", "audio", sub)
        sdir = os.path.join(audio_dir, "train", "segmentation", sub)
        for wav in sorted(f for f in os.listdir(adir) if f.endswith(".wav")):
            rec = wav[:-4]
            y, _ = librosa.load(os.path.join(adir, wav), sr=SR, mono=True)
            seg_csv = os.path.join(sdir, rec + ".csv")
            if os.path.exists(seg_csv):
                seg = pd.read_csv(seg_csv)
                par = seg[seg["speaker"].astype(str).str.upper() == "PAR"]
                parts = [y[int(b / 1000 * SR):int(e / 1000 * SR)]
                         for b, e in zip(par["begin"].astype(float), par["end"].astype(float))]
                if parts:
                    y = np.concatenate(parts)
            for i, w in enumerate(windows(y, win_s, hop_s)):
                dst = save(w, os.path.join(WAV_ROOT, "adresso", f"{rec}_{i}.wav"))
                rows.append((dst, label, rec))
    write_manifest(rows, out)


def prep_process(audio_dir, out, task, win_s, hop_s):
    """PROCESS three-class (HC / MCI / dementia) from dem-info.csv, fixed windows."""
    meta = pd.read_csv(os.path.join(audio_dir, "dem-info.csv"))
    col = {c.lower().replace("-", "").replace("_", ""): c for c in meta.columns}
    rows = []
    for _, r in meta.iterrows():
        rec = str(r[col["recordid"]]).strip()
        cls = str(r[col["class"]]).strip().lower()
        label = next((l for l in ("hc", "mci", "dementia") if cls.startswith(l)), None)
        if label is None:
            continue
        src = os.path.join(audio_dir, rec, f"{rec}__{task}.wav")
        if not os.path.exists(src):
            continue
        y, _ = librosa.load(src, sr=SR, mono=True)
        for i, w in enumerate(windows(y, win_s, hop_s)):
            dst = save(w, os.path.join(WAV_ROOT, "process", f"{rec}__{task}_{i}.wav"))
            rows.append((dst, label, rec))
    write_manifest(rows, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["adress", "adresso", "process"])
    ap.add_argument("--audio_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", default="CTD", choices=["CTD", "PFT", "SFT"],
                    help="PROCESS recording task")
    ap.add_argument("--win_s", type=float, default=8.0)
    ap.add_argument("--hop_s", type=float, default=4.0)
    args = ap.parse_args()
    if args.dataset == "adress":
        prep_adress(args.audio_dir, args.out)
    elif args.dataset == "adresso":
        prep_adresso(args.audio_dir, args.out, args.win_s, args.hop_s)
    else:
        prep_process(args.audio_dir, args.out, args.task, args.win_s, args.hop_s)


if __name__ == "__main__":
    main()
