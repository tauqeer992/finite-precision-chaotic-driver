"""
Compensation ablation v1 (18 Dec 2026), driver level.
Question: does SC-XF beat controls where degradation is real?
Arms (competent port, frac_top8 unless stated):
  12-bit: none / naive / counter / state / scxf, pert_bits 6 and 9
  16-bit magnification: none / scxf(9)  [extractor-replacement control
          is competent-16 frac_top8 none, from factorial run]
N=30 paired keys (same seed as factorial), warmup 5000, steps 10000,
cycle horizon 50000 (counter phase in state key), merge check 1-LSB.
Per-key CSV + summary CSV.
Usage: python experiment_compensation.py [--quick]
"""
from __future__ import annotations

import argparse
import csv
import platform
import sys
import time

import numpy as np

import driver_core as dc
from experiment_factorial import KEY_LO, KEY_HI, WARMUP, cycle_batch, perturb_keys


def configs():
    out = [dc.competent_config(12, extractor="frac_top8", comp="none")]
    for comp in ("naive", "counter", "state", "scxf"):
        for bp in (6, 9):
            out.append(dc.competent_config(12, extractor="frac_top8",
                                           comp=comp, pert_bits=bp))
    out.append(dc.competent_config(16, extractor="magnification", comp="none"))
    out.append(dc.competent_config(16, extractor="magnification",
                                   comp="scxf", pert_bits=9))
    out.append(dc.competent_config(16, extractor="frac_top8", comp="none"))
    return out


def run(n_keys=30, steps=10_000, horizon=50_000, out_prefix="compensation"):
    print(f"python {sys.version.split()[0]} | numpy {np.__version__} | "
          f"{platform.platform()}")
    print(f"N={n_keys} keys, warmup={WARMUP}, steps={steps}, horizon={horizon}")
    rng = np.random.default_rng(20261218)
    keys = rng.uniform(KEY_LO, KEY_HI, size=(n_keys, 4))
    rows, summary = [], []
    for cfg in configs():
        t0 = time.time()
        states, byt, sat = dc.generate(keys, cfg, warmup=WARMUP, steps=steps)
        cyc = cycle_batch(keys, cfg, horizon)
        pk = perturb_keys(keys, cfg)
        st2, _, _ = dc.generate(np.vstack([keys, pk]), cfg, warmup=0,
                                steps=WARMUP + 2000)
        merged = np.all(st2[:, :n_keys] == st2[:, n_keys:], axis=2)
        merge_step = []
        for k in range(n_keys):
            idx = np.where(merged[:, k])[0]
            merge_step.append(int(idx[0]) if len(idx) else None)
        ents = []
        for k in range(n_keys):
            ent = dc.shannon_entropy_bytes(byt[:, k, :])
            ents.append(ent)
            rows.append({"config": cfg.label(), "comp": cfg.comp,
                         "pert_bits": cfg.pert_bits, "key": k,
                         "ks_entropy": round(ent, 4),
                         "cycle_transient": cyc[k][0],
                         "cycle_length": cyc[k][1],
                         "merge_step": merge_step[k],
                         "state_absmax": round(float(np.abs(states[:, k]).max()), 3)})
        lams = [lam for _, lam in cyc if lam is not None]
        s = {"config": cfg.label(), "comp": cfg.comp, "pert_bits": cfg.pert_bits,
             "ks_entropy_med": round(float(np.median(ents)), 4),
             "ks_entropy_min": round(float(np.min(ents)), 4),
             "cycles": f"{len(lams)}/{n_keys}",
             "cycle_len_med": int(np.median(lams)) if lams else None,
             "merged_keys": f"{sum(1 for m in merge_step if m is not None)}/{n_keys}",
             "saturations_total": sat,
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
        run(n_keys=3, steps=2_000, horizon=2_000, out_prefix="compensation_quick")
    else:
        run()
