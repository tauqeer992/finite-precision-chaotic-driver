"""
Interleaved timing v1 (18 Dec 2026).
Configs: float64 frac, competent16 frac/mag, competent12 frac none/SC-XF.
Generator: 131072 steps (256x256 cipher keystream length), 1 key.
Cipher: encrypt 256x256 synthetic, 1 key.
Interleaved order, reps=15 (quick 3), median/IQR reported.
Run plugged in, laptop awake, nothing else heavy.
Usage: python experiment_timing.py [--quick]
"""
from __future__ import annotations

import argparse
import csv
import platform
import sys
import time

import numpy as np

import driver_core as dc
import cipher_core as cc
from experiment_cipher import synthetic_image
from experiment_factorial import WARMUP

CONFIGS = [
    dc.Config("float64", extractor="frac_top8"),
    dc.competent_config(16, extractor="frac_top8"),
    dc.competent_config(16, extractor="magnification"),
    dc.competent_config(12, extractor="frac_top8"),
    dc.competent_config(12, extractor="frac_top8", comp="scxf", pert_bits=6),
]
KEY = np.array([[1.0, 1.0, 0.0, 0.0]])


def run(reps=15, size=256, out_prefix="timing"):
    print(f"python {sys.version.split()[0]} | numpy {np.__version__} | "
          f"{platform.platform()}")
    print(f"reps={reps}, image {size}x{size}, interleaved")
    img = synthetic_image(size, size)
    steps = 2 * size * size  # cipher keystream length
    gen_t = {c.label(): [] for c in CONFIGS}
    cip_t = {c.label(): [] for c in CONFIGS}
    for rep in range(reps):
        order = CONFIGS[rep % len(CONFIGS):] + CONFIGS[:rep % len(CONFIGS)]
        for cfg in order:
            t0 = time.perf_counter()
            dc.generate(KEY, cfg, warmup=WARMUP, steps=steps)
            gen_t[cfg.label()].append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            cc.encrypt_many(img, KEY, cfg)
            cip_t[cfg.label()].append(time.perf_counter() - t0)
        print(f"rep {rep + 1}/{reps} done")
    rows = []
    for cfg in CONFIGS:
        g = np.array(gen_t[cfg.label()]) * 1000
        c = np.array(cip_t[cfg.label()]) * 1000
        r = {"config": cfg.label(),
             "gen_ms_med": round(float(np.median(g)), 2),
             "gen_ms_iqr": round(float(np.percentile(g, 75) - np.percentile(g, 25)), 2),
             "cipher_ms_med": round(float(np.median(c)), 2),
             "cipher_ms_iqr": round(float(np.percentile(c, 75) - np.percentile(c, 25)), 2),
             "reps": reps}
        rows.append(r); print(r)
    with open(f"{out_prefix}_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {out_prefix}_summary.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        run(reps=3, size=64, out_prefix="timing_quick")
    else:
        run()
