"""Summarise result.json files into a table and plot the learned lambdas.

Runs are grouped by directory name without the trailing _s<seed>_f<fold>.
Each metric is computed per (seed, fold) run and reported as mean and std.

python scripts/04_collect_and_plot.py --runs results/runs --out results
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

METRICS = ("acc", "f1", "uar", "auc")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--select", default="test_selected", choices=["test_selected", "val_selected"],
                    help="which epoch's scores to summarise")
    ap.add_argument("--lambda_run", default="adress_merge_dual_s0_f0")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    groups = defaultdict(list)
    for path in glob.glob(os.path.join(args.runs, "*", "result.json")):
        name = re.sub(r"(_s\d+)?_f\d+$", "", os.path.basename(os.path.dirname(path)))
        with open(path) as f:
            groups[name].append(json.load(f))

    rows = []
    for name, results in sorted(groups.items()):
        row = {"config": name, "runs": len(results), "trainable": results[0]["trainable"]}
        for m in METRICS:
            v = [100 * r[args.select][m] for r in results if not np.isnan(r[args.select][m])]
            if v:
                row[m] = f"{np.mean(v):.1f} ± {np.std(v):.1f}"
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    print(table.to_string(index=False))

    lam_path = os.path.join(args.runs, args.lambda_run, "lambda.pt")
    if os.path.exists(lam_path):
        lam = torch.load(lam_path).numpy()
        x = np.arange(1, lam.shape[0] + 1)
        plt.figure(figsize=(6, 3.2))
        plt.plot(x, lam[:, 0], "o-", label=r"$\lambda_{\mathrm{emo}}$")
        plt.plot(x, lam[:, 1], "s-", label=r"$\lambda_{\mathrm{asr}}$")
        plt.xlabel("Layer")
        plt.ylabel("Merging coefficient")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(args.out, "lambda.pdf"))


if __name__ == "__main__":
    main()
