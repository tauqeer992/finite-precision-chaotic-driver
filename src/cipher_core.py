"""
Cipher core v1 (18 Dec 2026): Alshehri-inspired reimplementation.

Declared resolutions of ambiguities in Alshehri 2025 (see
alshehri-fidelity-extraction.md). This is NOT claimed to be the exact
Alshehri cipher, which cannot be reproduced as printed:
  * (p,q,r)=(10,10,3), dt=0.01 RK4, warmup 5000 (preliminaries version).
  * Keystreams K1..K6, rule stream k, selector stream L: consecutive
    MN-byte chunks of extractor output (2MN driver steps, 4 bytes/step).
    Paper does not define their generation.
  * Permutation: bijective argsort of chaotic state values. Paper's
    pi(i)=tent(a,b,i) mod 3MN is not bijective in general.
  * Symbolic stage at BIT level (8 symbols/byte). Paper's pair-to-symbol
    encoding maps 4 bit-pairs to 4 one-bit symbols and is lossy.
  * Final diffusion index 0 uses feedback byte K4(0)/K5(0)/K6(0) cyclically
    (paper states recurrence for i>0 only).
  * m(i), tau(i) from keystream LSBs with (0,0) flipped to (0,1), as in
    paper's key-space section; theta(i)=L(i) mod 3; rho(i)=(k(i) mod 8)+1,
    psi_rho = complement for even rho, identity for odd rho (declared).
Encryption and decryption are exact inverses; self-test verifies
bit-exact recovery across arithmetic configurations.
"""
from __future__ import annotations

import numpy as np

import driver_core as dc

WARMUP = 5000


def _streams(z0: np.ndarray, cfg: dc.Config, mn: int):
    """Generate keystreams and permutation values from driver."""
    steps = 2 * mn
    states, byt, sat = dc.generate(z0[None, :], cfg, warmup=WARMUP, steps=steps)
    flat = byt[:, 0, :].ravel()                    # 8*mn bytes
    chunks = [flat[i * mn:(i + 1) * mn].astype(np.int64) for i in range(8)]
    K1, K2, K3, K4, K5, K6, k_rule, L_sel = chunks
    perm_vals = states[:, 0, :].ravel()[:3 * mn]
    perm = np.argsort(perm_vals, kind="stable")    # bijective
    return (K1, K2, K3, K4, K5, K6, k_rule, L_sel), perm, sat


def _diffuse1(R, G, B, K1, K2, K3):
    R1 = (np.cumsum(R + K1 + K2) + K2[0]) % 256
    G1 = (np.cumsum(G + K2 + R1) + K3[0]) % 256
    B1 = (np.cumsum(B + K3 + G1) + K1[0]) % 256
    return R1, G1, B1


def _undiffuse1(R1, G1, B1, K1, K2, K3):
    def prev(X, init):
        return np.concatenate([[init], X[:-1]])
    R = (R1 - K1 - K2 - prev(R1, K2[0])) % 256
    G = (G1 - K2 - R1 - prev(G1, K3[0])) % 256
    B = (B1 - K3 - G1 - prev(B1, K1[0])) % 256
    return R, G, B


def _diffuse2(X, K):
    return (np.cumsum(X + K) + K[0]) % 256


def _undiffuse2(Y, K):
    prev = np.concatenate([[K[0]], Y[:-1]])
    return (Y - K - prev) % 256


def _symbolic(R, G, B, k_rule, L_sel, K1, K2, K4, inverse=False):
    """Bit-level Ant operators, triangular across channels per bit."""
    rho = (k_rule % 8) + 1
    comp = (rho % 2 == 0).astype(np.int64)         # psi complement flag
    m = ((K4 ^ K1) & 1).astype(np.int64)
    tau = ((K4 ^ K2) & 1).astype(np.int64)
    tau = np.where((m == 0) & (tau == 0), 1, tau)
    theta = L_sel % 3
    # operator ids per theta: 0=xor,1=add(m),2=sub(tau); f(v) per operator
    ops = {0: (0, 1, 2), 1: (2, 0, 1), 2: (1, 2, 0)}
    out = [np.zeros_like(R), np.zeros_like(G), np.zeros_like(B)]
    chans = [R, G, B]
    for bit in range(8):
        r = ((R >> bit) & 1) ^ comp
        g = ((G >> bit) & 1) ^ comp
        b = ((B >> bit) & 1) ^ comp
        f = [None, None, None]
        for t in range(3):
            sel = theta == t
            o1, o2, o3 = ops[t]
            def fv(op, v):
                if op == 0:
                    return v
                if op == 1:
                    return v ^ m
                return (1 - v) ^ tau
            if not inverse:
                r2 = r ^ fv(o1, g)
                g2 = g ^ fv(o2, b)
                b2 = b ^ fv(o3, r2)
            else:
                # inputs are r',g',b'; inverse order: b=b'^f3(r'),
                # g=g'^f2(b), r=r'^f1(g)
                b2 = b ^ fv(o3, r)
                g2 = g ^ fv(o2, b2)
                r2 = r ^ fv(o1, g2)
            for j, val in enumerate((r2, g2, b2)):
                if f[j] is None:
                    f[j] = np.zeros_like(val)
                f[j] = np.where(sel, val, f[j])
        for j in range(3):
            out[j] |= ((f[j] ^ comp) & 1) << bit
    return out[0], out[1], out[2]


def _encrypt_with(img, streams, perm):
    M, N, _ = img.shape
    mn = M * N
    (K1, K2, K3, K4, K5, K6, k_rule, L_sel) = streams
    R = img[:, :, 0].ravel().astype(np.int64)
    G = img[:, :, 1].ravel().astype(np.int64)
    B = img[:, :, 2].ravel().astype(np.int64)
    R1, G1, B1 = _diffuse1(R, G, B, K1, K2, K3)
    V = np.concatenate([R1, G1, B1])
    Vp = np.empty_like(V); Vp[perm] = V
    R2, G2, B2 = Vp[:mn], Vp[mn:2 * mn], Vp[2 * mn:]
    R3, G3, B3 = _symbolic(R2, G2, B2, k_rule, L_sel, K1, K2, K4)
    R5 = _diffuse2(R3, K4); G5 = _diffuse2(G3, K5); B5 = _diffuse2(B3, K6)
    return np.stack([R5, G5, B5], axis=1).reshape(M, N, 3).astype(np.uint8)


def encrypt(img: np.ndarray, z0: np.ndarray, cfg: dc.Config):
    """img: (M,N,3) uint8. Returns (cipher uint8, saturations)."""
    mn = img.shape[0] * img.shape[1]
    streams, perm, sat = _streams(z0, cfg, mn)
    return _encrypt_with(img, streams, perm), sat


def encrypt_many(img: np.ndarray, keys: np.ndarray, cfg: dc.Config):
    """Encrypt same image under many keys; driver stepped as one batch.
    Returns (list of ciphers, saturations total)."""
    mn = img.shape[0] * img.shape[1]
    states, byt, sat = dc.generate(keys, cfg, warmup=WARMUP, steps=2 * mn)
    ciphers = []
    for k in range(len(keys)):
        flat = byt[:, k, :].ravel()
        streams = tuple(flat[i * mn:(i + 1) * mn].astype(np.int64)
                        for i in range(8))
        perm = np.argsort(states[:, k, :].ravel()[:3 * mn], kind="stable")
        ciphers.append(_encrypt_with(img, streams, perm))
    return ciphers, sat


def decrypt(cipher: np.ndarray, z0: np.ndarray, cfg: dc.Config):
    M, N, _ = cipher.shape
    mn = M * N
    (K1, K2, K3, K4, K5, K6, k_rule, L_sel), perm, sat = _streams(z0, cfg, mn)
    R5 = cipher[:, :, 0].ravel().astype(np.int64)
    G5 = cipher[:, :, 1].ravel().astype(np.int64)
    B5 = cipher[:, :, 2].ravel().astype(np.int64)
    R3 = _undiffuse2(R5, K4); G3 = _undiffuse2(G5, K5); B3 = _undiffuse2(B5, K6)
    R2, G2, B2 = _symbolic(R3, G3, B3, k_rule, L_sel, K1, K2, K4, inverse=True)
    Vp = np.concatenate([R2, G2, B2])
    V = Vp[perm]
    R1, G1, B1 = V[:mn], V[mn:2 * mn], V[2 * mn:]
    R, G, B = _undiffuse1(R1, G1, B1, K1, K2, K3)
    img = np.stack([R, G, B], axis=1).reshape(M, N, 3).astype(np.uint8)
    return img, sat


def metrics(cipher: np.ndarray, cipher2: np.ndarray | None = None) -> dict:
    out = {"entropy": round(dc.shannon_entropy_bytes(cipher), 4)}
    if cipher2 is not None:
        diff = cipher != cipher2
        out["npcr_pct"] = round(100.0 * float(diff.mean()), 4)
        out["uaci_pct"] = round(
            100.0 * float(np.abs(cipher.astype(int) - cipher2.astype(int)).mean()) / 255.0, 4)
    return out


def self_test() -> None:
    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    const = np.zeros((16, 16, 3), dtype=np.uint8)
    z0 = np.array([1.123, 1.988, 0.543, 0.247])
    cfgs = [dc.Config("float64", extractor="frac_top8"),
            dc.Config("float64", extractor="magnification"),
            dc.competent_config(16, extractor="frac_top8"),
            dc.competent_config(16, extractor="magnification"),
            dc.competent_config(12, extractor="frac_top8"),
            dc.Config("naive", 16, 11, extractor="frac_top8")]
    for cfg in cfgs:
        for im in (img, const):
            c, sat = encrypt(im, z0, cfg)
            rec, _ = decrypt(c, z0, cfg)
            assert np.array_equal(rec, im), f"decryption failed {cfg.label()}"
        print(cfg.label(), metrics(c), "sat", sat, "decrypt OK")
    print("cipher self-test OK: bit-exact recovery all configs")


if __name__ == "__main__":
    self_test()


def encrypt_many_multi(images, keys: np.ndarray, cfg: dc.Config):
    """Encrypt several same-size images under many keys, streams generated
    once per key. Returns (ciphers[image][key], saturations total)."""
    mn = images[0].shape[0] * images[0].shape[1]
    states, byt, sat = dc.generate(keys, cfg, warmup=WARMUP, steps=2 * mn)
    out = [[None] * len(keys) for _ in images]
    for k in range(len(keys)):
        flat = byt[:, k, :].ravel()
        streams = tuple(flat[i * mn:(i + 1) * mn].astype(np.int64)
                        for i in range(8))
        perm = np.argsort(states[:, k, :].ravel()[:3 * mn], kind="stable")
        for ii, img in enumerate(images):
            out[ii][k] = _encrypt_with(img, streams, perm)
    return out, sat
