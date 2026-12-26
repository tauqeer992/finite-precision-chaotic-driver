"""
STS bitstream export v1 (18 Dec 2026).
Configs: float64 frac, competent16 frac, competent16 mag,
competent12 frac none, competent12 frac SC-XF bp6.
100 sequences x 1,000,000 bits each, distinct keys (seed 20261219),
warmup 5000, bytes pooled over 4 components in order, MSB first.
Writes sts_<name>.bin (12,500,000 bytes) + sts_manifest.csv with SHA-256.
Usage: python export_sts.py [--quick]  (quick: 2 seq x 8000 bits)
Then run official NIST STS 2.1.2, all tests, defaults, binary input.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import platform
import sys

import numpy as np

import driver_core as dc
from experiment_factorial import KEY_LO, KEY_HI, WARMUP

CONFIGS = [
    ("float64_frac", dc.Config("float64", extractor="frac_top8")),
    ("comp16_frac", dc.competent_config(16, extractor="frac_top8")),
    ("comp16_mag", dc.competent_config(16, extractor="magnification")),
    ("comp12_frac_none", dc.competent_config(12, extractor="frac_top8")),
    ("comp12_frac_scxf", dc.competent_config(12, extractor="frac_top8",
                                             comp="scxf", pert_bits=6)),
]


def run(n_seq=100, n_bits=1_000_000, prefix="sts"):
    print(f"python {sys.version.split()[0]} | numpy {np.__version__} | "
          f"{platform.platform()}")
    n_bytes = n_bits // 8
    steps = n_bytes // 4
    rng = np.random.default_rng(20261219)
    keys = rng.uniform(KEY_LO, KEY_HI, size=(n_seq, 4))
    rows = []
    for name, cfg in CONFIGS:
        _, byt, sat = dc.generate(keys, cfg, warmup=WARMUP, steps=steps)
        data = byt.transpose(1, 0, 2).reshape(-1).tobytes()
        assert len(data) == n_seq * n_bytes, len(data)
        fn = f"{prefix}_{name}.bin"
        with open(fn, "wb") as f:
            f.write(data)
        sha = hashlib.sha256(data).hexdigest()
        ones = float(np.unpackbits(np.frombuffer(data, dtype=np.uint8)).mean())
        rows.append({"file": fn, "config": cfg.label(), "sequences": n_seq,
                     "bits_per_sequence": n_bits, "bytes": len(data),
                     "sha256": sha, "ones_fraction": round(ones, 8),
                     "saturations_total": sat})
        print(rows[-1])
    with open(f"{prefix}_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {prefix}_manifest.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        run(n_seq=2, n_bits=8_000, prefix="sts_quick")
    else:
        run()
