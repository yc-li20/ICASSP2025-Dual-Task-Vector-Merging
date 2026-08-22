#!/usr/bin/env python3
"""
步骤7：汇总所有 runs 的结果成一张表（均值±标准差），并画 λ(l) 分层曲线（ICASSP 招牌图）。
用法： python scripts/07_collect_and_plot.py
产出： results_summary.csv, fig_lambda.pdf
"""
import glob, json, os, re, numpy as np, torch
import pandas as pd
import matplotlib.pyplot as plt

# runs 与产出默认在 $RESULTS（home/projects/results），本地跑则用当前目录
BASE = os.environ.get("RESULTS", ".")

# ---- 1) 汇总结果表 ----
rows={}
for f in glob.glob(os.path.join(BASE,"runs","*","result.json")):
    name=re.sub(r"_s\d+$","",os.path.basename(os.path.dirname(f)))
    r=json.load(open(f)); rows.setdefault(name,[]).append(r)
recs=[]
for name,rs in rows.items():
    rec={"exp":name}
    for m in ["acc","f1","uar","auc"]:
        v=[x[m] for x in rs]; rec[m]=f"{np.mean(v):.3f}±{np.std(v):.3f}"
    rec["trainable"]=rs[0]["trainable"]; rec["n_seed"]=len(rs)
    recs.append(rec)
df=pd.DataFrame(recs).sort_values("exp")
out_csv=os.path.join(BASE,"results_summary.csv")
df.to_csv(out_csv,index=False)
print(df.to_string(index=False)); print("表已存",out_csv)

# ---- 2) λ 分层曲线（用 proposal seed0）----
lam_path=os.path.join(BASE,"runs","proposal_s0","lambda.pt")
if os.path.exists(lam_path):
    lam=torch.sigmoid(torch.load(lam_path)).numpy()  # [L,2]
    L=lam.shape[0]; x=np.arange(L)
    plt.figure(figsize=(6,3.2))
    plt.plot(x,lam[:,0],"o-",label=r"$\lambda_{Emo}$")
    plt.plot(x,lam[:,1],"s-",label=r"$\lambda_{ASR}$")
    plt.xlabel("Layer (after pruning)"); plt.ylabel("Learned merge weight")
    plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
    fig_out=os.path.join(BASE,"fig_lambda.pdf")
    plt.savefig(fig_out); print("已保存",fig_out)
else:
    print("未找到",lam_path,"— 先跑 proposal 再画图")
