"""
Factorial degradation experiment v1 (18 Dec 2026), driver level.
Factors: port (float64/float32/naive/competent) x word length
(24/16/12/8) x extractor (magnification/frac_top8).
N=30 paired keys from frozen key box, warmup 5000.
Per-key raw CSV + summary CSV. No hardcoded results.

Metrics per key: keystream entropy (pooled 4 components, stated steps),
exact cycle transient/length within horizon (censored labelled),
key sensitivity: byte disagreement after 1-LSB (fixed) / 1-ULP (float)
perturbation of z1(0), saturations (config total).
Usage: python experiment_factorial.py [--quick]
"""
from __future__ import annotations

import argparse
import csv
import platform
import sys
import time

import numpy as np

import driver_core as dc

KEY_LO = [0.5, 0.5, -0.5, -0.5]
KEY_HI = [1.5, 1.5, 0.5, 0.5]
WARMUP = 5000


def configs():
    out = []
    for extractor in ("magnification", "frac_top8"):
        out.append(dc.Config("float64", extractor=extractor))
        out.append(dc.Config("float32", extractor=extractor))
        for tb in (24, 16, 12, 8):
            out.append(dc.Config("naive", tb, tb - 5, extractor=extractor))
            out.append(dc.competent_config(tb, extractor=extractor))
    return out


def cycle_batch(keys: np.ndarray, cfg: dc.Config, horizon: int):
    """Exact transient/cycle per key, stepping all keys together."""
    state = dc.init_state(keys, cfg)
    seen = [dict() for _ in range(len(keys))]
    result = [(None, None)] * len(keys)
    remaining = set(range(len(keys)))
    for i in range(horizon):
        if not remaining:
            break
        for k in list(remaining):
            key = tuple(state[k].tolist())
            if cfg.comp != "none":
                key = key + (i % (1 << cfg.pert_bits),)
            if key in seen[k]:
                result[k] = (seen[k][key], i - seen[k][key])
                remaining.discard(k)
            else:
                seen[k][key] = i
        if cfg.port == "competent":
            state, _ = dc.step_competent(state, cfg)
            state = dc.compensate(state, cfg, i)
        elif cfg.port == "naive":
            z = dc.step_naive(state / cfg.scales, cfg)
            state = np.round(z * cfg.scales).astype(np.int64)
            state = dc.compensate(state, cfg, i)
        else:
            state = dc.step_float(state, cfg)
    return result


def perturb_keys(keys: np.ndarray, cfg: dc.Config) -> np.ndarray:
    """1 LSB (fixed, z1 format) / 1 ULP (float) perturbation of z1(0)."""
    p = keys.copy()
    if cfg.port == "float64":
        p[:, 0] = np.nextafter(p[:, 0], np.inf)
    elif cfg.port == "float32":
        p[:, 0] = np.nextafter(p[:, 0].astype(np.float32),
                               np.float32(np.inf)).astype(np.float64)
    else:
        p[:, 0] = p[:, 0] + 1.0 / (1 << cfg.fracs[0])
    return p


def run(n_keys=30, steps=10_000, horizon=50_000, sens_steps=2_000,
        out_prefix="factorial"):
    print(f"python {sys.version.split()[0]} | numpy {np.__version__} | "
          f"{platform.platform()}")
    print(f"N={n_keys} keys, warmup={WARMUP}, steps={steps}, "
          f"cycle horizon={horizon}, sens steps={sens_steps}")
    rng = np.random.default_rng(20261218)
    keys = rng.uniform(KEY_LO, KEY_HI, size=(n_keys, 4))
    rows, summary = [], []
    for cfg in configs():
        t0 = time.time()
        states, byt, sat = dc.generate(keys, cfg, warmup=WARMUP, steps=steps)
        cyc = cycle_batch(keys, cfg, horizon)
        # key sensitivity: paired perturbed keys; byte disagreement after
        # warmup and exact merge step (trajectories becoming identical)
        pk = perturb_keys(keys, cfg)
        both = np.vstack([keys, pk])
        st2, byt2, _ = dc.generate(both, cfg, warmup=0,
                                   steps=WARMUP + sens_steps)
        disagree = (byt2[WARMUP:, :n_keys] != byt2[WARMUP:, n_keys:]).mean(axis=(0, 2))
        merged = np.all(st2[:, :n_keys] == st2[:, n_keys:], axis=2)
        merge_step = []
        for k in range(n_keys):
            idx = np.where(merged[:, k])[0]
            merge_step.append(int(idx[0]) if len(idx) else None)
        ents = []
        for k in range(n_keys):
            ent = dc.shannon_entropy_bytes(byt[:, k, :])
            ents.append(ent)
            rows.append({
                "config": cfg.label(), "key": k,
                "ks_entropy": round(ent, 4),
                "cycle_transient": cyc[k][0], "cycle_length": cyc[k][1],
                "key_disagree_pct": round(100 * float(disagree[k]), 3),
                "merge_step": merge_step[k],
                "state_absmax": round(float(np.abs(states[:, k]).max()), 3),
            })
        n_cyc = sum(1 for _, lam in cyc if lam is not None)
        s = {"config": cfg.label(),
             "alphabet": dc.extractor_alphabet(cfg),
             "ks_entropy_med": round(float(np.median(ents)), 4),
             "ks_entropy_min": round(float(np.min(ents)), 4),
             "cycles": f"{n_cyc}/{n_keys}",
             "key_disagree_med_pct": round(100 * float(np.median(disagree)), 3),
             "merged_keys": f"{sum(1 for m in merge_step if m is not None)}/{n_keys}",
             "saturations_total": sat,
             "seconds": round(time.time() - t0, 1)}
        summary.append(s)
        print(s)
    with open(f"{out_prefix}_perkey.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(f"{out_prefix}_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader(); w.writerows(summary)
    print(f"wrote {out_prefix}_perkey.csv and {out_prefix}_summary.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="3 keys, small horizons (smoke only)")
    args = ap.parse_args()
    if args.quick:
        run(n_keys=3, steps=2_000, horizon=2_000, sens_steps=500,
            out_prefix="factorial_quick")
    else:
        run()
