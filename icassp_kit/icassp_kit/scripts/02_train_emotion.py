#!/usr/bin/env python3
"""
步骤2：全参微调一个“干净”的情感源模型（WavLMForSequenceClassification）。
产出的权重与 microsoft/wavlm-large 同源、无 wrapper，ΔW 可直接相减 —— 这就是你自己的 Emotion 源。

用法：
  python scripts/02_train_emotion.py --csv data/emotion_iemocap.csv \
        --base microsoft/wavlm-large --out ckpt/emo_wavlm --epochs 12

中文分支同理，把 --base 换成你的中文 XLSR base，--csv 换成中文情感数据即可。
"""
import argparse, pandas as pd, numpy as np, torch, os
from datasets import Dataset, Audio
from transformers import (AutoFeatureExtractor, AutoModelForAudioClassification,
                          TrainingArguments, Trainer)
from sklearn.metrics import accuracy_score, f1_score, recall_score

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--csv",required=True)
    ap.add_argument("--base",default="microsoft/wavlm-large")
    ap.add_argument("--out",required=True)
    ap.add_argument("--epochs",type=int,default=12)
    ap.add_argument("--bs",type=int,default=4)
    ap.add_argument("--grad_accum",type=int,default=4)
    ap.add_argument("--lr",type=float,default=1e-5)
    ap.add_argument("--eval_fold",type=int,default=0)  # 用 fold0 做验证
    a=ap.parse_args()

    df=pd.read_csv(a.csv)
    labels=sorted(df.label.unique()); lab2id={l:i for i,l in enumerate(labels)}
    df["y"]=df.label.map(lab2id)
    tr=df[df.fold!=a.eval_fold]; va=df[df.fold==a.eval_fold]
    print("train",len(tr),"val",len(va),"labels",labels)

    fe=AutoFeatureExtractor.from_pretrained(a.base)
    def to_ds(d):
        ds=Dataset.from_dict({"audio":d.path.tolist(),"label":d.y.tolist()})
        return ds.cast_column("audio",Audio(sampling_rate=16000))
    def prep(b):
        arr=[x["array"] for x in b["audio"]]
        o=fe(arr,sampling_rate=16000,padding=True,return_tensors="pt",
             max_length=16000*10,truncation=True)
        o["labels"]=b["label"]; return o
    dtr=to_ds(tr).map(prep,batched=True,batch_size=16,remove_columns=["audio"])
    dva=to_ds(va).map(prep,batched=True,batch_size=16,remove_columns=["audio"])

    model=AutoModelForAudioClassification.from_pretrained(
        a.base,num_labels=len(labels),label2id=lab2id,
        id2label={i:l for l,i in lab2id.items()})
    # 全参微调：只冻 CNN 特征提取器（惯例），Transformer 全部训练 -> ΔW 非零
    model.freeze_feature_encoder()

    def metrics(p):
        pred=np.argmax(p.predictions,axis=1); y=p.label_ids
        return {"acc":accuracy_score(y,pred),
                "f1":f1_score(y,pred,average="macro"),
                "uar":recall_score(y,pred,average="macro")}
    args=TrainingArguments(
        output_dir=a.out,per_device_train_batch_size=a.bs,
        per_device_eval_batch_size=a.bs,gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr,num_train_epochs=a.epochs,warmup_ratio=0.1,
        eval_strategy="epoch",save_strategy="epoch",load_best_model_at_end=True,
        metric_for_best_model="uar",logging_steps=20,fp16=torch.cuda.is_available(),
        report_to="none")
    tr_=Trainer(model=model,args=args,train_dataset=dtr,eval_dataset=dva,
                compute_metrics=metrics)
    tr_.train()
    tr_.save_model(a.out); fe.save_pretrained(a.out)
    print("最佳验证：",tr_.evaluate())
    print("情感源已保存到",a.out)

if __name__=="__main__": main()
