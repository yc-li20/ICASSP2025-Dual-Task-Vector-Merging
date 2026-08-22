#!/usr/bin/env python3
"""
核心模块：Adaptive Dual Task Vector Merging。
- 冻结 base 权重 W0
- 每层可学习标量 λ_emo(l), λ_asr(l)（sigmoid 约束到 [0,1]）
- 有效权重 W = W0 + λ_emo·ΔW_emo + λ_asr·ΔW_asr
- 叠加 LoRA 低秩增量（可选）
- 支持层剪枝（删掉指定层）
被 05_train_ad.py 调用。无需单独运行。
"""
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoModel

# 要注入 task vector 的 Linear 子模块名后缀（WavLM/wav2vec2 通用）
TARGET_SUFFIX = ("q_proj","k_proj","v_proj","out_proj","intermediate_dense","output_dense")

def compute_delta(base_sd, ft_sd):
    """返回 {param_name: ΔW}，仅对齐得上的 encoder Linear 权重。自动剥离 wrapper 前缀。"""
    if not any(k in ft_sd for k in base_sd):
        for pref in ["backbone_model.","backbone.","model.","wavlm.","wav2vec2.","ssl_model."]:
            st={k[len(pref):]:v for k,v in ft_sd.items() if k.startswith(pref)}
            if any(k in base_sd for k in st): ft_sd=st; break
    delta={}
    for k,v in base_sd.items():
        if k in ft_sd and ft_sd[k].shape==v.shape and k.endswith(".weight") \
           and any(s in k for s in TARGET_SUFFIX) and "encoder.layers" in k:
            delta[k]=(ft_sd[k]-v).float()
    return delta

class MergedLinear(nn.Module):
    def __init__(self, base_lin, name, layer_idx, lam, de=None, da=None, lora_r=0):
        super().__init__()
        self.name=name; self.li=layer_idx; self.lam=lam  # lam: 共享的 [L,2] Parameter
        self.register_buffer("W0", base_lin.weight.data.clone())
        self.bias = base_lin.bias
        self.register_buffer("de", de if de is not None else torch.zeros_like(self.W0))
        self.register_buffer("da", da if da is not None else torch.zeros_like(self.W0))
        self.has_e = de is not None; self.has_a = da is not None
        self.lora_r=lora_r
        if lora_r>0:
            o,i=self.W0.shape
            self.lora_A=nn.Parameter(torch.zeros(lora_r,i))
            self.lora_B=nn.Parameter(torch.zeros(o,lora_r))
            nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)
    def forward(self,x):
        le,la=torch.sigmoid(self.lam[self.li,0]), torch.sigmoid(self.lam[self.li,1])
        W=self.W0
        if self.has_e: W=W+le*self.de
        if self.has_a: W=W+la*self.da
        out=F.linear(x,W,self.bias)
        if self.lora_r>0:
            out=out + F.linear(F.linear(x,self.lora_A),self.lora_B)
        return out

def _get_layers(model):
    # WavLM/wav2vec2: model.encoder.layers
    return model.encoder.layers

def prune_layers(model, keep_idx):
    layers=_get_layers(model)
    kept=nn.ModuleList([layers[i] for i in keep_idx])
    model.encoder.layers=kept
    model.config.num_hidden_layers=len(kept)
    return model

def inject(model, delta_emo, delta_asr, use_emo, use_asr, lora_r,
           orig_layer_ids):
    """把每个目标 Linear 换成 MergedLinear，并接上共享 λ。
    orig_layer_ids：剪枝后每个保留层对应的原始层号（用于取对应 ΔW）。"""
    L=len(_get_layers(model))
    lam=nn.Parameter(torch.zeros(L,2))  # 初始 sigmoid(0)=0.5
    model.register_parameter("merge_lambda", lam)
    for new_li, orig_li in enumerate(orig_layer_ids):
        layer=_get_layers(model)[new_li]
        for mname,mod in layer.named_modules():
            if isinstance(mod,nn.Linear) and any(mname.endswith(s) for s in TARGET_SUFFIX):
                full=f"encoder.layers.{orig_li}.{mname}.weight"
                de=delta_emo.get(full) if use_emo else None
                da=delta_asr.get(full) if use_asr else None
                ml=MergedLinear(mod, full, new_li, lam, de, da, lora_r)
                # 把 ml 挂回父模块
                parent=layer
                *path,last=mname.split(".")
                for p in path: parent=getattr(parent,p)
                setattr(parent,last,ml)
    return model, lam

def freeze_base(model):
    for n,p in model.named_parameters():
        if "lora_" in n or n.endswith("merge_lambda"):
            p.requires_grad=True
        else:
            p.requires_grad=False

class ADClassifier(nn.Module):
    """冻结的 merged 编码器 + 轻量分类头（mean-pool -> 2 类）。"""
    def __init__(self, encoder, hidden, n_cls=2):
        super().__init__()
        self.enc=encoder
        self.head=nn.Sequential(nn.Linear(hidden,256),nn.ReLU(),
                                nn.Dropout(0.1),nn.Linear(256,n_cls))
    def forward(self, input_values, attention_mask=None, labels=None):
        h=self.enc(input_values,attention_mask=attention_mask).last_hidden_state
        pooled=h.mean(1)
        logits=self.head(pooled)
        loss=F.cross_entropy(logits,labels) if labels is not None else None
        return {"loss":loss,"logits":logits}
