"""Extract emotion and ASR task vectors relative to the base encoder.

python scripts/02_extract_task_vectors.py \
    --base facebook/wav2vec2-large-robust \
    --emo audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim \
    --asr facebook/wav2vec2-large-robust-ft-libri-960h \
    --out task_vectors.pt
"""
import argparse
from collections import defaultdict

import torch
from transformers import AutoModel, AutoModelForAudioClassification, AutoModelForCTC

from model_merge import compute_delta


def load_state_dict(name, head_cls):
    try:
        return head_cls.from_pretrained(name).state_dict()
    except Exception:
        return AutoModel.from_pretrained(name).state_dict()


def print_layer_norms(delta, base_sd, tag):
    per_layer = defaultdict(list)
    for k, v in delta.items():
        li = int(k.split("encoder.layers.")[1].split(".")[0])
        per_layer[li].append(v.norm().item() / base_sd[k].norm().item())
    print(f"{tag}: relative ||dW|| per layer")
    for li in sorted(per_layer):
        print(f"  layer {li:2d}  {sum(per_layer[li]) / len(per_layer[li]):.3e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--emo", required=True)
    ap.add_argument("--asr", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base_sd = AutoModel.from_pretrained(args.base).state_dict()
    d_emo = compute_delta(base_sd, load_state_dict(args.emo, AutoModelForAudioClassification))
    d_asr = compute_delta(base_sd, load_state_dict(args.asr, AutoModelForCTC))
    print_layer_norms(d_emo, base_sd, "emotion")
    print_layer_norms(d_asr, base_sd, "asr")
    torch.save({"emo": d_emo, "asr": d_asr}, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
