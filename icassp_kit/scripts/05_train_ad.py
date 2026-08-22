#!/usr/bin/env python3
"""
步骤5：在 ADReSS 上训练/评测。用命令行开关切换 proposal 与各消融，覆盖整个实验矩阵。

开关：
  --use_emo / --use_asr      是否注入情感/ASR 向量
  --lora_r 8                 LoRA 秩（0=不加 LoRA）
  --prune "0,2,4,...,22"     保留哪些原始层（不传=不剪枝，保留全部）
  --learn_lambda / --fix_lambda_emo 0.5 --fix_lambda_asr 0.5   λ 学习 vs 固定
  --seed 0/1/2               多种子

用法示例（proposal）：
  python scripts/05_train_ad.py --csv data/adress.csv --base microsoft/wavlm-large \
    --task_vectors ckpt/task_vectors.pt --use_emo --use_asr --lora_r 8 \
    --prune "0,2,4,6,8,10,12,14,16,18,20,22" --learn_lambda --seed 0 --out runs/proposal_s0
"""
import argparse, pandas as pd, numpy as np, torch, os, json
from datasets import Dataset, Audio
from transformers import AutoFeatureExtractor, AutoModel
from sklearn.metrics import accuracy_score,f1_score,recall_score,roc_auc_score
from model_merge import compute_delta, prune_layers, inject, freeze_base, ADClassifier

def set_seed(s):
    import random; random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def build(a, hidden):
    enc=AutoModel.from_pretrained(a.base)
    L0=enc.config.num_hidden_layers
    keep=list(range(L0)) if not a.prune else [int(x) for x in a.prune.split(",")]
    enc=prune_layers(enc, keep)
    tv=torch.load(a.task_vectors) if a.task_vectors else {"emo":{},"asr":{}}
    enc,lam=inject(enc, tv["emo"], tv["asr"], a.use_emo, a.use_asr, a.lora_r,
                   orig_layer_ids=keep)
    if not a.learn_lambda:
        lam.requires_grad=False
        with torch.no_grad():
            import math
            def inv(v): return math.log(v/(1-v))
            lam[:,0]=inv(a.fix_lambda_emo); lam[:,1]=inv(a.fix_lambda_asr)
    model=ADClassifier(enc,hidden)
    freeze_base(model.enc)
    for p in model.head.parameters(): p.requires_grad=True
    return model, lam

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--csv",required=True); ap.add_argument("--base",required=True)
    ap.add_argument("--task_vectors",default="")
    ap.add_argument("--use_emo",action="store_true"); ap.add_argument("--use_asr",action="store_true")
    ap.add_argument("--lora_r",type=int,default=0)
    ap.add_argument("--prune",default="")
    ap.add_argument("--learn_lambda",action="store_true")
    ap.add_argument("--fix_lambda_emo",type=float,default=0.5)
    ap.add_argument("--fix_lambda_asr",type=float,default=0.5)
    ap.add_argument("--seed",type=int,default=0); ap.add_argument("--out",required=True)
    ap.add_argument("--epochs",type=int,default=20); ap.add_argument("--lr",type=float,default=1e-4)
    ap.add_argument("--bs",type=int,default=4)
    a=ap.parse_args(); set_seed(a.seed); os.makedirs(a.out,exist_ok=True)

    df=pd.read_csv(a.csv); lab2id={"control":0,"ad":1}; df["y"]=df.label.map(lab2id)
    tr=df[(df.split=="train")]; te=df[df.split=="test"]
    fe=AutoFeatureExtractor.from_pretrained(a.base)
    cfg=AutoModel.from_pretrained(a.base).config; hidden=cfg.hidden_size

    def to_loader(d,shuffle):
        ds=Dataset.from_dict({"audio":d.path.tolist(),"label":d.y.tolist()}).cast_column("audio",Audio(sampling_rate=16000))
        def prep(b):
            arr=[x["array"] for x in b["audio"]]
            o=fe(arr,sampling_rate=16000,padding=True,return_tensors="pt",max_length=16000*15,truncation=True)
            o["labels"]=torch.tensor(b["label"]); return o
        ds=ds.map(prep,batched=True,batch_size=a.bs,remove_columns=["audio"])
        ds.set_format("torch")
        return torch.utils.data.DataLoader(ds,batch_size=a.bs,shuffle=shuffle)

    dev="cuda" if torch.cuda.is_available() else "cpu"
    model,lam=build(a,hidden); model.to(dev)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=a.lr)
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"可训练参数: {trainable:,}")

    dl_tr=to_loader(tr,True); dl_te=to_loader(te,False)
    te_spk=te.speaker.tolist()   # test 顺序不打乱，可与预测对齐
    def spk_level(scores, labels, spks):
        # 同一说话人的 chunk 概率取平均 -> 说话人级判定与指标
        import collections
        agg=collections.defaultdict(list); ylab={}
        for sc,y,sp in zip(scores,labels,spks):
            agg[sp].append(sc); ylab[sp]=y
        spk=list(agg); ps=[np.mean(agg[s]) for s in spk]
        yt=[ylab[s] for s in spk]; pd_=[int(p>=0.5) for p in ps]
        return (accuracy_score(yt,pd_),f1_score(yt,pd_,average="macro"),
                recall_score(yt,pd_,average="macro"),roc_auc_score(yt,ps))
    for ep in range(a.epochs):
        model.train()
        for b in dl_tr:
            iv=b["input_values"].to(dev); lb=b["labels"].to(dev)
            am=b.get("attention_mask"); am=am.to(dev) if am is not None else None
            out=model(iv,attention_mask=am,labels=lb)
            out["loss"].backward(); opt.step(); opt.zero_grad()
        # eval
        model.eval(); P=[];Y=[];S=[]
        with torch.no_grad():
            for b in dl_te:
                iv=b["input_values"].to(dev)
                am=b.get("attention_mask"); am=am.to(dev) if am is not None else None
                lo=model(iv,attention_mask=am)["logits"].softmax(-1).cpu().numpy()
                P+=lo.argmax(1).tolist(); S+=lo[:,1].tolist(); Y+=b["labels"].tolist()
        # chunk 级（仅参考）与说话人级（论文报告用）
        c_acc=accuracy_score(Y,P)
        acc,f1,uar,auc=spk_level(S,Y,te_spk)
        print(f"ep{ep}: [spk] acc={acc:.4f} f1={f1:.4f} uar={uar:.4f} auc={auc:.4f}  (chunk acc={c_acc:.4f})")
    res={"acc":acc,"f1":f1,"uar":uar,"auc":auc,"level":"speaker",
         "trainable":trainable,"seed":a.seed}
    json.dump(res,open(os.path.join(a.out,"result.json"),"w"),indent=2)
    torch.save(lam.detach().cpu(),os.path.join(a.out,"lambda.pt"))  # 供画 λ 曲线
    print("结果:",res,"-> 已存",a.out)

if __name__=="__main__": main()
