#!/usr/bin/env python3
"""
步骤3：从情感源模型和 ASR 源模型提取 task vector（ΔW），存成 .pt 供 merging 使用。
同时打印每层 ‖ΔW‖，顺便完成“主干是否被真正微调”的校验。

用法：
  python scripts/03_extract_task_vectors.py \
     --base microsoft/wavlm-large \
     --emo ckpt/emo_wavlm \
     --asr patrickvonplaten/wavlm-libri-clean-100h-large \
     --out ckpt/task_vectors.pt
"""
import argparse, torch
from transformers import AutoModel, AutoModelForAudioClassification, AutoModelForCTC
from model_merge import compute_delta

def load(name, kind):
    for L in ({"cls":[AutoModelForAudioClassification,AutoModel],
               "ctc":[AutoModelForCTC,AutoModel]}[kind]):
        try: return L.from_pretrained(name,trust_remote_code=True).state_dict()
        except Exception: pass
    raise RuntimeError(f"load fail {name}")

def summarize(delta,base_sd,tag):
    import collections
    per=collections.defaultdict(list)
    for k,v in delta.items():
        li=int(k.split("encoder.layers.")[1].split(".")[0])
        rel=v.norm().item()/(base_sd[k].norm().item()+1e-8)
        per[li].append(rel)
    print(f"\n[{tag}] 各层平均 ΔW 相对范数：")
    zero=0
    for li in sorted(per):
        m=sum(per[li])/len(per[li]); zero+= (m<1e-4)
        print(f"  layer {li:2d}: {m:.4e}")
    if zero>len(per)*0.8:
        print(f"  ❌ {tag} 主干几乎没变，task vector 无效！换 checkpoint。")
    else:
        print(f"  ✅ {tag} task vector 有效。")

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--base",required=True)
    ap.add_argument("--emo",required=True)
    ap.add_argument("--asr",required=True)
    ap.add_argument("--out",required=True)
    a=ap.parse_args()
    base=AutoModel.from_pretrained(a.base).state_dict()
    de=compute_delta(base, load(a.emo,"cls"))
    da=compute_delta(base, load(a.asr,"ctc"))
    summarize(de,base,"Emotion"); summarize(da,base,"ASR")
    torch.save({"emo":de,"asr":da}, a.out)
    print("\n已保存 task vectors ->",a.out)
