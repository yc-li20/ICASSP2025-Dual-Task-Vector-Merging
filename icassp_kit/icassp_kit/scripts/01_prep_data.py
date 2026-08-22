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

# 重采样音频输出根目录：默认 data/wav16k，可用环境变量 WAV16K_ROOT 覆盖(CSD3 上指到 rds/cache)
WAV_ROOT = os.environ.get("WAV16K_ROOT", "data/wav16k")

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
        dst = os.path.join(WAV_ROOT,"ravdess", os.path.basename(f))
        resave_16k(f, dst)
        rows.append((dst, lab, spk))
    write(rows, out, speaker_fold=True)

# ---- IEMOCAP（扁平 wav 文件夹 + emo_name_trans.txt 标签文件）----
# 标签文件每行 tab 分隔：<情感>\t<文件名.wav>\t<转写>   例：Ang<TAB>Ses05F_script03_2_F018.wav<TAB>...
# 4 类：ang / hap(+exc) / neu / sad，其余情感丢弃（IEMOCAP 通用做法）。
def prep_iemocap(audio_dir, out, label_txt=None):
    if not label_txt:
        raise SystemExit("IEMOCAP 需要 --label_txt 指向 emo_name_trans.txt")
    lab_map={"ang":"ang","hap":"hap","exc":"hap","neu":"neu","sad":"sad"}
    rows=[]; miss=0
    for line in open(label_txt, encoding="utf-8", errors="ignore"):
        parts=line.rstrip("\n").split("\t")
        if len(parts)<2: continue
        emo_raw, wavname = parts[0].strip(), parts[1].strip()
        emo=emo_raw.lower()[:3]                     # "Ang"->"ang"
        if emo not in lab_map: continue
        src=os.path.join(audio_dir, wavname)
        if not os.path.exists(src): miss+=1; continue
        # 说话人：Session 号 + 该句说话人性别（最后一段的 F/M），如 Ses05F_..._F018 -> "5F"
        base=os.path.splitext(wavname)[0]
        sess=base[3:5].lstrip("0") or "0"          # "05" -> "5"
        m=re.search(r"_([FM])\d+$", base)
        gender=m.group(1) if m else "X"
        spk=f"{sess}{gender}"                       # 10 个说话人：1F,1M,...,5F,5M
        dst=os.path.join(WAV_ROOT,"iemocap", wavname)
        resave_16k(src,dst)
        rows.append((dst, lab_map[emo], spk))
    if miss: print(f"⚠️ 标签里有 {miss} 个文件在音频文件夹中找不到，已跳过")
    if not rows:
        raise SystemExit("没匹配到任何文件：检查 --audio_dir 是否是那堆 wav 所在文件夹")
    # 按说话人做 5-fold，speaker-independent
    write(rows, out, speaker_fold=True, fold_by_speaker=True)

# ---- ADReSS：官方 train/test，cc(control)/cd(dementia) 子目录 ----
# 默认用 Normalised_audio-chunks（一人多段，短片段）；--source full 用整段。
# 说话人 id：chunk 文件名第一个 '-' 前的 token（如 S001-7-4266-... -> S001）。
def prep_adress(audio_dir, out, source="chunks"):
    subroot = "Normalised_audio-chunks" if source=="chunks" else "Full_wave_enhanced_audio"
    def speaker_of(fname):
        base=os.path.basename(fname)
        return base.split("-")[0] if source=="chunks" else base.split(".")[0]
    rows=[]
    for split,root in [("train",os.path.join(audio_dir,"train")),
                       ("test",os.path.join(audio_dir,"test"))]:
        for lab,sub in [("control","cc"),("ad","cd")]:
            d=os.path.join(root,subroot,sub)
            if not os.path.isdir(d): d=os.path.join(root,sub)
            for f in glob.glob(os.path.join(d,"*.wav")):
                dst=os.path.join(WAV_ROOT,"adress",split,os.path.basename(f))
                resave_16k(f,dst)
                rows.append((dst, lab, speaker_of(f), split))
    if not rows:
        raise SystemExit(f"没匹配到文件：确认 {subroot}/cc,cd 结构和 --audio_dir")
    # train 按说话人做 5-fold（同一人所有 chunk 同 fold，防泄漏）；test 用官方划分
    tr_spks=sorted(set(r[2] for r in rows if r[3]=="train"))
    import random; random.seed(42); random.shuffle(tr_spks)
    spk2fold={s:i%5 for i,s in enumerate(tr_spks)}
    os.makedirs(os.path.dirname(out),exist_ok=True)
    with open(out,"w",newline="") as fo:
        w=csv.writer(fo); w.writerow(["path","label","speaker","split","fold"])
        for p,l,s,sp in rows:
            fold = spk2fold.get(s,0) if sp=="train" else -1
            w.writerow([p,l,s,sp,fold])
    ntr=sum(1 for r in rows if r[3]=="train"); nte=sum(1 for r in rows if r[3]=="test")
    nspk_tr=len(tr_spks); nspk_te=len(set(r[2] for r in rows if r[3]=="test"))
    print(f"写出 {out}: train {ntr} 段/{nspk_tr} 人, test {nte} 段/{nspk_te} 人 (source={source})")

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
    ap.add_argument("--label_txt",default=None,help="IEMOCAP 的 emo_name_trans.txt")
    ap.add_argument("--source",default="chunks",choices=["chunks","full"],
                    help="ADReSS 音频源：chunks(默认,一人多段) 或 full(整段)")
    a=ap.parse_args()
    if a.dataset=="iemocap":
        prep_iemocap(a.audio_dir, a.out, a.label_txt)
    elif a.dataset=="adress":
        prep_adress(a.audio_dir, a.out, a.source)
    else:
        prep_ravdess(a.audio_dir,a.out)
