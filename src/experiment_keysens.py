"""
Key-sensitivity perturbation-size sweep v1 (18 Dec 2026), driver level.
Perturb z1(0) by k LSB (fixed) / k ULP (float), k in 1,2,4,8,16,32,64.
Configs: float64, competent24/16/12, naive16, competent12+scxf bp6.
frac_top8. N=30 paired keys. Metrics: merged fraction within
warmup+2000 steps, merge-step median, byte disagreement % after warmup
over 2000 steps.
Usage: python experiment_keysens.py [--quick]
"""
from __future__ import annotations

import argparse
import csv
import platform
import sys
import time

import numpy as np

import driver_core as dc
from experiment_factorial import KEY_LO, KEY_HI, WARMUP

SIZES = [1, 2, 4, 8, 16, 32, 64]


def configs():
    return [
        dc.Config("float64", extractor="frac_top8"),
        dc.competent_config(24, extractor="frac_top8"),
        dc.competent_config(16, extractor="frac_top8"),
        dc.competent_config(12, extractor="frac_top8"),
        dc.Config("naive", 16, 11, extractor="frac_top8"),
        dc.competent_config(12, extractor="frac_top8", comp="scxf", pert_bits=6),
    ]


def perturb(keys, cfg, k):
    pk = keys.copy()
    if cfg.port in ("float64", "float32"):
        pk[:, 0] = np.nextafter(pk[:, 0], np.inf)
        for _ in range(k - 1):
            pk[:, 0] = np.nextafter(pk[:, 0], np.inf)
    else:
        pk[:, 0] = pk[:, 0] + k / cfg.scales[0]
    return pk


def run(n_keys=30, steps=2_000, out_prefix="keysens"):
    print(f"python {sys.version.split()[0]} | numpy {np.__version__} | "
          f"{platform.platform()}")
    print(f"N={n_keys} keys, warmup={WARMUP}, steps={steps}, sizes={SIZES}")
    rng = np.random.default_rng(20261218)
    keys = rng.uniform(KEY_LO, KEY_HI, size=(n_keys, 4))
    rows, summary = [], []
    for cfg in configs():
        t0 = time.time()
        base_states, base_bytes, _ = dc.generate(keys, cfg, warmup=WARMUP,
                                                 steps=steps)
        for k in SIZES:
            pk = perturb(keys, cfg, k)
            st, byt, _ = dc.generate(np.vstack([keys, pk]), cfg, warmup=0,
                                     steps=WARMUP + steps)
            merged = np.all(st[:, :n_keys] == st[:, n_keys:], axis=2)
            ms = []
            for i in range(n_keys):
                idx = np.where(merged[:, i])[0]
                ms.append(int(idx[0]) if len(idx) else None)
            # byte disagreement from post-warmup perturbed stream vs base
            _, pbytes, _ = dc.generate(pk, cfg, warmup=WARMUP, steps=steps)
            dis = [100.0 * float(np.mean(base_bytes[:, i] != pbytes[:, i]))
                   for i in range(n_keys)]
            for i in range(n_keys):
                rows.append({"config": cfg.label(), "pert_lsb": k, "key": i,
                             "merge_step": ms[i],
                             "byte_disagree_pct": round(dis[i], 4)})
            s = {"config": cfg.label(), "pert_lsb": k,
                 "merged": f"{sum(1 for m in ms if m is not None)}/{n_keys}",
                 "merge_step_med": float(np.median([m for m in ms if m is not None]))
                 if any(m is not None for m in ms) else None,
                 "disagree_med_pct": round(float(np.median(dis)), 4),
                 "seconds": round(time.time() - t0, 1)}
            summary.append(s); print(s)
    with open(f"{out_prefix}_perkey.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(f"{out_prefix}_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader(); w.writerows(summary)
    print(f"wrote {out_prefix}_perkey.csv and {out_prefix}_summary.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        run(n_keys=3, steps=500, out_prefix="keysens_quick")
    else:
        run()
