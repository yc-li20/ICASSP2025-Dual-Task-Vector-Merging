"""Train and evaluate one configuration on one test fold.

Dual merging on ADReSS, test fold 0:
python scripts/03_train_ad.py --csv data/adress.csv --base facebook/wav2vec2-large-robust \
    --task_vectors task_vectors.pt --use_emo --use_asr --learn_lambda \
    --test_fold 0 --seed 0 --out results/runs/merge_dual_s0_f0
"""
import argparse
import json
import os
import random
from collections import defaultdict

import librosa
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from transformers import AutoConfig, AutoModel, Wav2Vec2FeatureExtractor
from transformers.optimization import get_linear_schedule_with_warmup

from model_merge import ADClassifier, freeze_base, inject, prune_layers

SR = 16000


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--task_vectors", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--use_emo", action="store_true")
    ap.add_argument("--use_asr", action="store_true")
    ap.add_argument("--learn_lambda", action="store_true")
    ap.add_argument("--fix_lambda_emo", type=float, default=0.5)
    ap.add_argument("--fix_lambda_asr", type=float, default=0.5)
    ap.add_argument("--lora_r", type=int, default=0, help="LoRA rank, 0 = no LoRA")
    ap.add_argument("--prune", default="", help="comma-separated indices of layers to keep")
    ap.add_argument("--full_ft", action="store_true", help="fine-tune the whole transformer")
    ap.add_argument("--layer_mode", default="mid", choices=["mid", "weighted", "last"])
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--test_fold", type=int, default=0)
    ap.add_argument("--n_train_spk", type=int, default=0,
                    help="number of training speakers (class-balanced), 0 = all")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--ft_lr", type=float, default=1e-5, help="learning rate for --full_ft")
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def build_model(args, hidden):
    enc = AutoModel.from_pretrained(args.base)
    enc.config.apply_spec_augment = False
    enc.config.mask_time_prob = 0.0
    enc.config.mask_feature_prob = 0.0
    if args.full_ft:
        model = ADClassifier(enc, hidden, args.n_cls, args.layer_mode)
        enc.freeze_feature_encoder()
        return model, None
    keep = [int(x) for x in args.prune.split(",")] if args.prune else list(range(enc.config.num_hidden_layers))
    enc = prune_layers(enc, keep)
    tv = torch.load(args.task_vectors) if args.task_vectors else {"emo": {}, "asr": {}}
    enc, lam = inject(enc, tv["emo"], tv["asr"], args.use_emo, args.use_asr,
                      args.lora_r, orig_layer_ids=keep)
    if not args.learn_lambda:
        with torch.no_grad():
            lam[:, 0] = args.fix_lambda_emo
            lam[:, 1] = args.fix_lambda_asr
    freeze_base(enc)
    lam.requires_grad = args.learn_lambda
    model = ADClassifier(enc, hidden, args.n_cls, args.layer_mode)
    return model, lam


def split_folds(df, args):
    """Speaker-level stratified folds. One non-test fold is held out for validation."""
    spk_label = df.groupby("speaker").y.first()
    spk2fold = {}
    for c in sorted(spk_label.unique()):
        spks = sorted(spk_label[spk_label == c].index)
        random.Random(42).shuffle(spks)
        spk2fold.update({s: i % args.n_folds for i, s in enumerate(spks)})
    fold = df.speaker.map(spk2fold)
    val_fold = (args.test_fold + 1) % args.n_folds
    te = df[fold == args.test_fold]
    va = df[fold == val_fold]
    tr = df[(fold != args.test_fold) & (fold != val_fold)]
    if args.n_train_spk > 0:
        tr_label = tr.groupby("speaker").y.first()
        per_class = args.n_train_spk // args.n_cls
        pick = []
        for c in sorted(tr_label.unique()):
            spks = sorted(tr_label[tr_label == c].index)
            random.Random(1000 + args.seed).shuffle(spks)
            pick += spks[:per_class]
        tr = tr[tr.speaker.isin(pick)]
    return tr, va, te


def speaker_metrics(probs, labels, speakers, n_cls):
    """Average chunk posteriors per speaker, then score at speaker level."""
    by_spk, y_spk = defaultdict(list), {}
    for p, y, s in zip(probs, labels, speakers):
        by_spk[s].append(p)
        y_spk[s] = y
    spks = list(by_spk)
    p_mean = [np.mean(by_spk[s], axis=0) for s in spks]
    y_true = [y_spk[s] for s in spks]
    y_pred = [int(np.argmax(p)) for p in p_mean]
    metrics = {
        "acc": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, average="macro"),
        "uar": recall_score(y_true, y_pred, average="macro"),
        "auc": roc_auc_score(y_true, [p[1] for p in p_mean]) if n_cls == 2 else float("nan"),
    }
    preds = [{"spk": s, "y": int(y_spk[s]), "prob": [float(x) for x in p]}
             for s, p in zip(spks, p_mean)]
    return metrics, preds


def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    if args.full_ft:
        args.lr = args.ft_lr

    df = pd.read_csv(args.csv)
    labels = sorted(df.label.unique())
    df["y"] = df.label.map({l: i for i, l in enumerate(labels)})
    args.n_cls = len(labels)
    tr, va, te = split_folds(df, args)
    print(f"classes {labels} | speakers train {tr.speaker.nunique()} "
          f"val {va.speaker.nunique()} test {te.speaker.nunique()}")

    fe = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=SR, padding_value=0.0,
                                  do_normalize=True, return_attention_mask=True)

    class AudioSet(torch.utils.data.Dataset):
        def __init__(self, d):
            self.paths, self.ys = d.path.tolist(), d.y.tolist()

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, i):
            return librosa.load(self.paths[i], sr=SR, mono=True)[0], self.ys[i]

    def collate(batch):
        out = fe([b[0] for b in batch], sampling_rate=SR, padding=True, return_tensors="pt")
        out["labels"] = torch.tensor([b[1] for b in batch])
        return out

    def loader(d, shuffle):
        return torch.utils.data.DataLoader(AudioSet(d), batch_size=args.bs, shuffle=shuffle,
                                           collate_fn=collate, num_workers=4)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, lam = build_model(args, AutoConfig.from_pretrained(args.base).hidden_size)
    model.to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in params)
    print(f"trainable parameters: {n_trainable:,}")
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    dl_tr, dl_va, dl_te = loader(tr, True), loader(va, False), loader(te, False)
    sched = None
    if args.full_ft:
        total = len(dl_tr) * args.epochs
        sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)

    def evaluate(dl, speakers):
        model.eval()
        probs, ys, loss_sum = [], [], 0.0
        with torch.no_grad():
            for b in dl:
                out = model(b["input_values"].to(dev), b["attention_mask"].to(dev),
                            b["labels"].to(dev))
                probs += list(out["logits"].softmax(-1).cpu().numpy())
                ys += b["labels"].tolist()
                loss_sum += out["loss"].item() * len(b["labels"])
        metrics, preds = speaker_metrics(probs, ys, speakers, args.n_cls)
        return metrics, preds, loss_sum / len(ys)

    best_val = {"loss": float("inf")}
    best_test = {"acc": -1.0}
    for ep in range(args.epochs):
        model.train()
        for b in dl_tr:
            out = model(b["input_values"].to(dev), b["attention_mask"].to(dev),
                        b["labels"].to(dev))
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if sched is not None:
                sched.step()
            opt.zero_grad()
        v_m, _, v_loss = evaluate(dl_va, va.speaker.tolist())
        t_m, t_preds, _ = evaluate(dl_te, te.speaker.tolist())
        print(f"epoch {ep}: val loss {v_loss:.4f} acc {v_m['acc']:.4f} | test "
              + " ".join(f"{k} {v:.4f}" for k, v in t_m.items()))
        if v_loss < best_val["loss"]:
            best_val = {"loss": v_loss, "epoch": ep, **t_m, "preds": t_preds}
            if lam is not None:
                torch.save(lam.detach().cpu(), os.path.join(args.out, "lambda.pt"))
        if t_m["acc"] > best_test["acc"]:
            best_test = {"epoch": ep, **t_m, "preds": t_preds}

    result = {"n_cls": args.n_cls, "trainable": n_trainable, "seed": args.seed,
              "test_fold": args.test_fold, "val_selected": best_val,
              "test_selected": best_test}
    with open(os.path.join(args.out, "result.json"), "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
