"""
Cipher robustness on standard images v1 (18 Dec 2026).
Question: does cipher-level masking (Table 4) hold across standard test
images, not only the declared synthetic image?
Images: every .png/.jpg/.jpeg/.bmp/.tif/.tiff in ./standard_images/
  - grayscale replicated to 3 channels (recorded), alpha dropped,
  - centre-cropped to 256x256 if larger (original shape + crop recorded),
  - SHA-256 of each source file recorded for provenance.
Configs: the 10 cipher configs (float64, competent 24/16/12, naive 16,
  both extractors) + competent-12 frac_top8 SC-XF bp6 compensation arm.
Per image x config: cipher entropy, differential NPCR/UACI (4 seeded
  one-pixel changes, median), key NPCR at 1-LSB/ULP and 64-LSB/ULP,
  bit-exact decryption check (key 0). 5 paired keys, same seed as before.
Usage: python experiment_robustness.py [--quick] [--keys N]
  --quick: 2 keys, 64x64 crop, first 2 images; synthetic fallback if the
  folder is empty (smoke only, never reportable). Full run refuses to
  start without real images.
Requires Pillow (pip install pillow) for image loading.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import platform
import sys
import time
from pathlib import Path

import numpy as np

import cipher_core as cc
import driver_core as dc
from experiment_cipher import configs as cipher_configs, synthetic_image
from experiment_factorial import KEY_LO, KEY_HI, perturb_keys

IMG_DIR = Path("standard_images")
EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def load_images(size):
    files = sorted(p for p in IMG_DIR.iterdir()
                   if p.suffix.lower() in EXTS) if IMG_DIR.is_dir() else []
    if not files:
        return []
    try:
        from PIL import Image
    except ImportError:
        sys.exit("Pillow not installed: run  pip install pillow  first.")
    out = []
    for p in files:
        raw = p.read_bytes()
        with Image.open(p) as im:
            arr = np.asarray(im)
        channels_in = 1 if arr.ndim == 2 else arr.shape[2]
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=2)
        elif arr.shape[2] > 3:
            arr = arr[:, :, :3]
        orig = arr.shape
        h, w = arr.shape[:2]
        if h > size or w > size:
            top, left = max((h - size) // 2, 0), max((w - size) // 2, 0)
            arr = arr[top:top + size, left:left + size]
        out.append({"name": p.name, "img": np.ascontiguousarray(arr, np.uint8),
                    "orig_shape": f"{orig[0]}x{orig[1]}x{channels_in}",
                    "sha256": hashlib.sha256(raw).hexdigest()[:16]})
        print(f"image {p.name}: {orig} -> {arr.shape}, sha256 {out[-1]['sha256']}")
    return out


def configs():
    out = cipher_configs()
    out.append(dc.competent_config(12, extractor="frac_top8",
                                   comp="scxf", pert_bits=6))
    return out

def prepared(keys, cfg, mn):
    """Keystreams+permutations per key, generated once and reused across
    images (streams depend on key/config/size only, not image content).
    Mirrors cipher_core.encrypt_many exactly; verified in --quick."""
    states, byt, sat = dc.generate(keys, cfg, warmup=cc.WARMUP, steps=2 * mn)
    out = []
    for k in range(len(keys)):
        flat = byt[:, k, :].ravel()
        streams = tuple(flat[i * mn:(i + 1) * mn].astype(np.int64)
                        for i in range(8))
        perm = np.argsort(states[:, k, :].ravel()[:3 * mn], kind="stable")
        out.append((streams, perm))
    return out, sat


def encrypt_prepared(img, prep):
    return [cc._encrypt_with(img, streams, perm) for streams, perm in prep]


def run(n_keys=5, size=256, max_images=None, out_prefix="robustness",
        allow_synthetic=False):
    print(f"python {sys.version.split()[0]} | numpy {np.__version__} | "
          f"{platform.platform()}")
    images = load_images(size)
    if not images:
        if not allow_synthetic:
            sys.exit(f"No images in {IMG_DIR}/ -- put 4-5 standard images "
                     "there first. Full run will not use synthetic data.")
        print("WARNING: no standard images; synthetic smoke image only, "
              "results are NOT reportable.")
        images = [{"name": "SYNTHETIC_SMOKE_ONLY",
                   "img": synthetic_image(size, size),
                   "orig_shape": f"{size}x{size}x3", "sha256": "none"}]
    if max_images:
        images = images[:max_images]
    shapes = {im["img"].shape[:2] for im in images}
    if len(shapes) != 1:
        sys.exit(f"Images must share one cropped size, got {shapes}. "
                 "Use images at least 256x256 so all crop to 256x256.")
    h, w = shapes.pop()
    print(f"N={n_keys} keys, {len(images)} image(s), size {h}x{w}")
    rng = np.random.default_rng(20261218)
    keys = rng.uniform(KEY_LO, KEY_HI, size=(n_keys, 4))
    # differential variants per image (same seeded positions as cipher run)
    for im in images:
        drng = np.random.default_rng(99)
        im["diffs"] = []
        for _ in range(4):
            di, dj, dch = (int(drng.integers(h)), int(drng.integers(w)),
                           int(drng.integers(3)))
            d = im["img"].copy()
            d[di, dj, dch] = (int(d[di, dj, dch]) + 1) % 256
            im["diffs"].append(d)
    rows, summary = [], []
    for ci, cfg in enumerate(configs()):
        t0 = time.time()
        prep, sat = prepared(keys, cfg, h * w)
        pk = perturb_keys(keys, cfg)
        prep_pk, _ = prepared(pk, cfg, h * w)
        keys_big = keys.copy()
        if cfg.port in ("float64", "float32"):
            keys_big[:, 0] += 64 * np.spacing(keys[:, 0])
        else:
            keys_big[:, 0] += 64.0 / (1 << cfg.fracs[0])
        prep_big, _ = prepared(keys_big, cfg, h * w)
        if allow_synthetic and ci == 0:
            ref, _ = cc.encrypt_many(images[0]["img"], keys, cfg)
            mine = encrypt_prepared(images[0]["img"], prep)
            assert all(np.array_equal(a, b) for a, b in zip(ref, mine)), \
                "prepared-stream mismatch vs encrypt_many"
            print("prepared-stream check vs encrypt_many: identical")
        for im in images:
            img = im["img"]
            base = encrypt_prepared(img, prep)
            diffs = [encrypt_prepared(d, prep) for d in im["diffs"]]
            keyc = encrypt_prepared(img, prep_pk)
            bigc = encrypt_prepared(img, prep_big)
            dec, _ = cc.decrypt(base[0], keys[0], cfg)
            decrypt_ok = bool(np.array_equal(dec, img))
            ents, dn, du, kn, bn = [], [], [], [], []
            for k in range(n_keys):
                m0 = cc.metrics(base[k])
                mds = [cc.metrics(base[k], diffs[t][k]) for t in range(4)]
                mk = cc.metrics(base[k], keyc[k])
                mb = cc.metrics(base[k], bigc[k])
                d_npcr = round(float(np.median([m["npcr_pct"] for m in mds])), 4)
                d_uaci = round(float(np.median([m["uaci_pct"] for m in mds])), 4)
                ents.append(m0["entropy"]); dn.append(d_npcr); du.append(d_uaci)
                kn.append(mk["npcr_pct"]); bn.append(mb["npcr_pct"])
                rows.append({"image": im["name"], "config": cfg.label(),
                             "key": k, "entropy": m0["entropy"],
                             "diff_npcr": d_npcr, "diff_uaci": d_uaci,
                             "key_npcr_1lsb": mk["npcr_pct"],
                             "key_npcr_64lsb": mb["npcr_pct"],
                             "key_uaci_64lsb": mb["uaci_pct"]})
            s = {"image": im["name"], "orig_shape": im["orig_shape"],
                 "sha256_16": im["sha256"], "config": cfg.label(),
                 "entropy_med": round(float(np.median(ents)), 4),
                 "diff_npcr_med": round(float(np.median(dn)), 4),
                 "diff_uaci_med": round(float(np.median(du)), 4),
                 "key_npcr_1lsb_med": round(float(np.median(kn)), 4),
                 "key_npcr_64lsb_med": round(float(np.median(bn)), 4),
                 "decrypt_bit_exact_key0": decrypt_ok,
                 "saturations_total": sat,
                 "seconds_cfg_total": round(time.time() - t0, 1)}
            summary.append(s); print(s)
            if not decrypt_ok:
                print("  !! DECRYPTION MISMATCH -- stop and report this line")
    with open(f"{out_prefix}_perkey.csv", "w", newline="") as f:
        wcsv = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wcsv.writeheader(); wcsv.writerows(rows)
    with open(f"{out_prefix}_summary.csv", "w", newline="") as f:
        wcsv = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        wcsv.writeheader(); wcsv.writerows(summary)
    print(f"wrote {out_prefix}_perkey.csv and {out_prefix}_summary.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--keys", type=int, default=5)
    args = ap.parse_args()
    if args.quick:
        run(n_keys=2, size=64, max_images=2, out_prefix="robustness_quick",
            allow_synthetic=True)
    else:
        run(n_keys=args.keys)
