"""
Cipher-level experiment v1 (18 Dec 2026).
Configs: float64, competent 24/16/12, naive 16, both extractors.
Image: deterministic synthetic 256x256 RGB (gradient + central square),
declared; standard images added later for robustness table.
Per key: cipher entropy, differential NPCR/UACI (one random pixel/channel
changed by +1), key NPCR/UACI at 1-LSB/1-ULP and at 64-LSB/ULP.
Per-key CSV + summary CSV.
Usage: python experiment_cipher.py [--quick]
"""
from __future__ import annotations

import argparse
import csv
import platform
import sys
import time

import numpy as np

import cipher_core as cc
import driver_core as dc
from experiment_factorial import KEY_LO, KEY_HI, perturb_keys


def synthetic_image(M=256, N=256):
    y, x = np.mgrid[0:M, 0:N]
    img = np.stack([(x * 255 // max(N - 1, 1)),
                    (y * 255 // max(M - 1, 1)),
                    ((x + y) * 255 // max(M + N - 2, 1))], axis=2).astype(np.uint8)
    img[M // 4:3 * M // 4, N // 4:3 * N // 4] = [200, 30, 90]
    return img


def configs():
    out = []
    for extractor in ("magnification", "frac_top8"):
        out.append(dc.Config("float64", extractor=extractor))
        for tb in (24, 16, 12):
            out.append(dc.competent_config(tb, extractor=extractor))
        out.append(dc.Config("naive", 16, 11, extractor=extractor))
    return out


def run(n_keys=5, size=256, out_prefix="cipher"):
    print(f"python {sys.version.split()[0]} | numpy {np.__version__} | "
          f"{platform.platform()}")
    print(f"N={n_keys} keys, image {size}x{size} synthetic")
    rng = np.random.default_rng(20261218)
    keys = rng.uniform(KEY_LO, KEY_HI, size=(n_keys, 4))
    img = synthetic_image(size, size)
    # differential image: one random pixel/channel +1 (seeded, recorded)
    drng = np.random.default_rng(99)
    diff_imgs = []
    for _ in range(4):
        di, dj, dch = (int(drng.integers(size)), int(drng.integers(size)),
                       int(drng.integers(3)))
        im = img.copy()
        im[di, dj, dch] = (int(im[di, dj, dch]) + 1) % 256
        diff_imgs.append(im)
        print(f"differential pixel ({di},{dj},ch{dch})")
    rows, summary = [], []
    for cfg in configs():
        t0 = time.time()
        multi, sat = cc.encrypt_many_multi([img] + diff_imgs, keys, cfg)
        base, diffs = multi[0], multi[1:]
        pk = perturb_keys(keys, cfg)
        keyc, _ = cc.encrypt_many(img, pk, cfg)
        # larger perturbation: 64 LSB/ULP on z1
        keys_big = keys.copy()
        if cfg.port in ("float64", "float32"):
            keys_big[:, 0] += 64 * np.spacing(keys[:, 0])
        else:
            keys_big[:, 0] += 64.0 / (1 << cfg.fracs[0])
        bigc, _ = cc.encrypt_many(img, keys_big, cfg)
        ents, dn, kn, bn = [], [], [], []
        for k in range(n_keys):
            m0 = cc.metrics(base[k])
            mds = [cc.metrics(base[k], diffs[t][k]) for t in range(len(diffs))]
            md = {"npcr_pct": round(float(np.median([m["npcr_pct"] for m in mds])), 4),
                  "uaci_pct": round(float(np.median([m["uaci_pct"] for m in mds])), 4)}
            mk = cc.metrics(base[k], keyc[k])
            mb = cc.metrics(base[k], bigc[k])
            ents.append(m0["entropy"]); dn.append(md["npcr_pct"])
            kn.append(mk["npcr_pct"]); bn.append(mb["npcr_pct"])
            rows.append({"config": cfg.label(), "key": k,
                         "entropy": m0["entropy"],
                         "diff_npcr": md["npcr_pct"], "diff_uaci": md["uaci_pct"],
                         "key_npcr_1lsb": mk["npcr_pct"],
                         "key_npcr_64lsb": mb["npcr_pct"],
                         "key_uaci_64lsb": mb["uaci_pct"]})
        s = {"config": cfg.label(),
             "entropy_med": round(float(np.median(ents)), 4),
             "diff_npcr_med": round(float(np.median(dn)), 4),
             "key_npcr_1lsb_med": round(float(np.median(kn)), 4),
             "key_npcr_64lsb_med": round(float(np.median(bn)), 4),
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
        run(n_keys=3, size=64, out_prefix="cipher_quick")
    else:
        run()
