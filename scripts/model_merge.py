"""Dual task vector merging for wav2vec 2.0 encoders."""
import torch
import torch.nn as nn
import torch.nn.functional as F

TARGET_SUFFIX = ("q_proj", "k_proj", "v_proj", "out_proj",
                 "intermediate_dense", "output_dense")
WRAPPER_PREFIXES = ("wav2vec2.", "backbone.", "model.")


def compute_delta(base_sd, ft_sd):
    """Return {name: ft - base} for the projection weights of the transformer layers."""
    if not any(k in ft_sd for k in base_sd):
        for pref in WRAPPER_PREFIXES:
            stripped = {k[len(pref):]: v for k, v in ft_sd.items() if k.startswith(pref)}
            if any(k in base_sd for k in stripped):
                ft_sd = stripped
                break
    delta = {}
    for k, v in base_sd.items():
        if ("encoder.layers" in k and k.endswith(".weight")
                and any(s in k for s in TARGET_SUFFIX)
                and k in ft_sd and ft_sd[k].shape == v.shape):
            delta[k] = (ft_sd[k] - v).float()
    return delta


class MergedLinear(nn.Module):
    """Linear layer with weight W0 + lam_emo * dW_emo + lam_asr * dW_asr (+ optional LoRA)."""

    def __init__(self, base_lin, layer_idx, lam, d_emo=None, d_asr=None, lora_r=0):
        super().__init__()
        self.layer_idx = layer_idx
        self.lam = lam
        self.register_buffer("W0", base_lin.weight.data.clone())
        self.bias = base_lin.bias
        self.has_emo = d_emo is not None
        self.has_asr = d_asr is not None
        self.register_buffer("d_emo", d_emo if self.has_emo else torch.zeros_like(self.W0))
        self.register_buffer("d_asr", d_asr if self.has_asr else torch.zeros_like(self.W0))
        self.lora_r = lora_r
        if lora_r > 0:
            out_dim, in_dim = self.W0.shape
            self.lora_A = nn.Parameter(torch.zeros(lora_r, in_dim))
            self.lora_B = nn.Parameter(torch.zeros(out_dim, lora_r))
            nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)

    @property
    def weight(self):
        W = self.W0
        if self.has_emo:
            W = W + self.lam[self.layer_idx, 0] * self.d_emo
        if self.has_asr:
            W = W + self.lam[self.layer_idx, 1] * self.d_asr
        if self.lora_r > 0:
            W = W + self.lora_B @ self.lora_A
        return W

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


def prune_layers(model, keep_idx):
    model.encoder.layers = nn.ModuleList([model.encoder.layers[i] for i in keep_idx])
    model.config.num_hidden_layers = len(keep_idx)
    return model


def inject(model, delta_emo, delta_asr, use_emo, use_asr, lora_r, orig_layer_ids):
    """Replace the target projections with MergedLinear and attach a shared [L, 2] lambda.

    orig_layer_ids maps each kept layer to its index in the unpruned model.
    """
    lam = nn.Parameter(torch.full((len(model.encoder.layers), 2), 0.5))
    model.register_parameter("merge_lambda", lam)
    for new_li, orig_li in enumerate(orig_layer_ids):
        layer = model.encoder.layers[new_li]
        for mname, mod in list(layer.named_modules()):
            if not (isinstance(mod, nn.Linear) and mname.endswith(TARGET_SUFFIX)):
                continue
            key = f"encoder.layers.{orig_li}.{mname}.weight"
            d_emo = delta_emo.get(key) if use_emo else None
            d_asr = delta_asr.get(key) if use_asr else None
            parent = layer
            *path, last = mname.split(".")
            for p in path:
                parent = getattr(parent, p)
            setattr(parent, last, MergedLinear(mod, new_li, lam, d_emo, d_asr, lora_r))
    return model, lam


def freeze_base(model):
    for n, p in model.named_parameters():
        p.requires_grad = "lora_" in n or n.endswith("merge_lambda")


class ADClassifier(nn.Module):
    """Encoder + layer readout + masked mean pooling + linear head.

    layer_mode: 'mid' (middle hidden state), 'weighted' (softmax-weighted sum of
    all hidden states) or 'last'.
    """

    def __init__(self, encoder, hidden, n_cls=2, layer_mode="mid"):
        super().__init__()
        self.enc = encoder
        self.layer_mode = layer_mode
        if layer_mode == "weighted":
            self.layer_w = nn.Parameter(torch.zeros(encoder.config.num_hidden_layers + 1))
        self.head = nn.Linear(hidden, n_cls)

    def forward(self, input_values, attention_mask=None, labels=None):
        hs = self.enc(input_values, attention_mask=attention_mask,
                      output_hidden_states=True).hidden_states
        if self.layer_mode == "weighted":
            w = torch.softmax(self.layer_w, 0).view(-1, 1, 1, 1)
            h = (torch.stack(hs, 0) * w).sum(0)
        elif self.layer_mode == "last":
            h = hs[-1]
        else:
            h = hs[len(hs) // 2]
        if attention_mask is not None:
            n_frames = self.enc._get_feat_extract_output_lengths(attention_mask.sum(-1)).long()
            mask = (torch.arange(h.size(1), device=h.device)[None, :]
                    < n_frames.to(h.device)[:, None]).unsqueeze(-1).float()
            pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        else:
            pooled = h.mean(1)
        logits = self.head(pooled)
        loss = F.cross_entropy(logits, labels) if labels is not None else None
        return {"loss": loss, "logits": logits}
