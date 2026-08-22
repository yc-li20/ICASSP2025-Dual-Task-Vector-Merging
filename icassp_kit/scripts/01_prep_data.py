#!/usr/bin/env python3
"""
步骤1：把原始音频数据整理成统一的 manifest（csv：path,label,speaker,fold）。
支持三种数据源，用 --dataset 选。全部重采样到 16kHz 单声道。

用法示例：
  # 先用免申请的 RAVDESS 跑通全流程
  python scripts/01_prep_data.py --dataset ravdess --audio_dir /data/RAVDESS --out data/emotion_ravdess.csv
  # IEMOCAP 批下来后（情感源正式版）
  python scripts/01_prep_data.py --dataset iemocap --audio_dir /data/IEMOCAP_full_release --out data/emotion_iemocap.csv
  # ADReSS（AD 检测主任务）
  python scripts/01_prep_data.py --dataset adress --audio_dir /data/ADReSS-IS2020-data --out data/adress.csv

输出的 csv 直接喂给 02_train_emotion.py 和 05_train_ad.py。
"""
import argparse, os, glob, re, csv
import soundfile as sf
import librosa
import numpy as np

def resave_16k(src, dst):
    y, sr = librosa.load(src, sr=16000, mono=True)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    sf.write(dst, y, 16000)

# ---- RAVDESS：文件名第3段是情感码 01-08 ----
RAV = {"01":"neutral","02":"calm","03":"happy","04":"sad",
       "05":"angry","06":"fearful","07":"disgust","08":"surprised"}
# 为和 IEMOCAP 对齐，映射到 4 类；不在 4 类的丢弃
RAV_TO4 = {"neutral":"neu","calm":"neu","happy":"hap","sad":"sad","angry":"ang"}

def prep_ravdess(audio_dir, out):
    rows=[]
    for f in glob.glob(os.path.join(audio_dir,"**","*.wav"), recursive=True):
        code = os.path.basename(f).split("-")
        if len(code)<3: continue
        emo = RAV.get(code[2])
        lab = RAV_TO4.get(emo)
        if lab is None: continue
        spk = code[6].split(".")[0] if len(code)>6 else "0"
        dst = os.path.join("data/wav16k/ravdess", os.path.basename(f))
        resave_16k(f, dst)
        rows.append((dst, lab, spk))
    write(rows, out, speaker_fold=True)

# ---- IEMOCAP：从 EmoEvaluation 文本解析标签，4类 ang/hap(+exc)/neu/sad ----
def prep_iemocap(audio_dir, out):
    lab_map={"ang":"ang","hap":"hap","exc":"hap","neu":"neu","sad":"sad"}
    rows=[]
    for sess in range(1,6):
        eval_dir=os.path.join(audio_dir,f"Session{sess}","dialog","EmoEvaluation")
        wav_root=os.path.join(audio_dir,f"Session{sess}","sentences","wav")
        for txt in glob.glob(os.path.join(eval_dir,"*.txt")):
            for line in open(txt):
                m=re.match(r"\[.*?\]\s+(\S+)\s+(\w+)\s+", line)
                if not m: continue
                utt, emo = m.group(1), m.group(2)
                if emo not in lab_map: continue
                wav=os.path.join(wav_root, utt.rsplit("_",1)[0], utt+".wav")
                if not os.path.exists(wav): continue
                dst=os.path.join("data/wav16k/iemocap", f"{utt}.wav")
                resave_16k(wav,dst)
                rows.append((dst, lab_map[emo], f"S{sess}"))  # speaker=Session 便于 LOSO
    # IEMOCAP 惯例：Session 作 fold，做 5-fold speaker-independent
    write(rows, out, speaker_fold=True, fold_by_speaker=True)

# ---- ADReSS：train 下有 cc(control)/cd(dementia) 两个子目录 ----
def prep_adress(audio_dir, out):
    rows=[]
    for split,root in [("train",os.path.join(audio_dir,"train")),
                       ("test",os.path.join(audio_dir,"test"))]:
        for lab,sub in [("control","cc"),("ad","cd")]:
            d=os.path.join(root,"Full_wave_enhanced_audio",sub)
            if not os.path.isdir(d):
                d=os.path.join(root,sub)
            for f in glob.glob(os.path.join(d,"*.wav")):
                dst=os.path.join("data/wav16k/adress",split,os.path.basename(f))
                resave_16k(f,dst)
                rows.append((dst, lab, os.path.basename(f).split(".")[0], split))
    # ADReSS 有官方 train/test；train 内部再做 5-fold
    os.makedirs(os.path.dirname(out),exist_ok=True)
    with open(out,"w",newline="") as fo:
        w=csv.writer(fo); w.writerow(["path","label","speaker","split","fold"])
        tr=[r for r in rows if r[3]=="train"]
        import random; random.seed(42); random.shuffle(tr)
        for i,r in enumerate(tr): w.writerow([r[0],r[1],r[2],"train",i%5])
        for r in rows:
            if r[3]=="test": w.writerow([r[0],r[1],r[2],"test",-1])
    print(f"写出 {out}: train {sum(1 for r in rows if r[3]=='train')}, test {sum(1 for r in rows if r[3]=='test')}")

def write(rows, out, speaker_fold=False, fold_by_speaker=False):
    os.makedirs(os.path.dirname(out),exist_ok=True)
    spks=sorted(set(r[2] for r in rows))
    spk2fold={s:i%5 for i,s in enumerate(spks)}
    with open(out,"w",newline="") as fo:
        w=csv.writer(fo); w.writerow(["path","label","speaker","fold"])
        for p,l,s in rows:
            fold = spk2fold[s] if (speaker_fold or fold_by_speaker) else 0
            w.writerow([p,l,s,fold])
    print(f"写出 {out}: {len(rows)} 条, {len(spks)} speakers, 标签分布：",
          {l:sum(1 for r in rows if r[1]==l) for l in set(r[1] for r in rows)})

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--dataset",required=True,choices=["ravdess","iemocap","adress"])
    ap.add_argument("--audio_dir",required=True)
    ap.add_argument("--out",required=True)
    a=ap.parse_args()
    {"ravdess":prep_ravdess,"iemocap":prep_iemocap,"adress":prep_adress}[a.dataset](a.audio_dir,a.out)
