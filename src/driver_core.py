"""
Route A canonical driver core v2 (18 Dec 2026).
v2 change: per-component Q formats. Range audit (reference z0=(1,1,0,0),
5000 warmup, 200k steps, float64) gives component ranges approx
z1 [-14.1,14.4], z2 [-18.6,19.0], z3 [-21.0,11.3], z4 [-57.1,60.3],
so uniform Q5 saturates even the reference attractor. Competent port
uses integer bits (5,6,6,7) incl. sign at every word length; naive
control keeps uniform Q5 exactly as the old emulator.

Purpose: ONE frozen implementation of the 4D chaotic driver under
  - float64 / float32 arithmetic,
  - the NAIVE saturating fixed-point port (control arm, replicates the
    Phase-2 emulator semantics), and
  - the COMPETENT fixed-point port (wide accumulator, dt as exact rational).

This file deliberately does NOT implement the full Alshehri cipher yet.
Cipher fidelity (KDF/nonce, tent selector, permutation, diffusions,
symbolic stage, decryption) is specified in SPEC.md and must be frozen
before cipher-level experiments. Driver-level degradation/extractor
experiments can be designed against this core.

No numba dependency: numpy only, so it runs anywhere Tauqeer runs Python.
All state batches are vectorised over seeds: shape (n_seeds, 4).
"""
from __future__ import annotations

import argparse
import csv
import platform
import sys
from dataclasses import dataclass

import numpy as np

# 4D system (Lai et al. via Alshehri 2025), p=q=10, r=3, dt=0.01:
#   dz1 = p (z2 - z1)
#   dz2 = z1 z3 + z4
#   dz3 = q - z1 z2
#   dz4 = r z2 z3
P, Q, R = 10, 10, 3
DT_NUM, DT_DEN = 1, 100          # dt = 1/100 exactly; never quantized to Q format


@dataclass(frozen=True)
class Config:
    """One frozen arithmetic configuration. Record this with every result."""
    port: str                    # 'float64' | 'float32' | 'naive' | 'competent'
    total_bits: int = 16         # fixed-point only
    frac_bits: int | tuple = 11  # int = uniform; tuple = per-component
    rounding: str = "nearest"    # competent only: 'nearest' (ties away) | 'trunc'
    extractor: str = "magnification"  # see extract_bytes()
    comp: str = "none"           # 'none'|'naive'|'counter'|'state'|'scxf'
    pert_bits: int = 9           # compensation mask width Bp

    @property
    def fracs(self) -> tuple:
        if isinstance(self.frac_bits, tuple):
            assert len(self.frac_bits) == 4
            return self.frac_bits
        return (self.frac_bits,) * 4

    @property
    def scales(self) -> np.ndarray:
        return np.array([1 << f for f in self.fracs], dtype=np.int64)

    def label(self) -> str:
        if self.port in ("float64", "float32"):
            return f"{self.port}/{self.extractor}/{self.comp}"
        fmt = ",".join(f"Q{self.total_bits - f}.{f}" for f in self.fracs)
        return f"{self.port}-{self.total_bits}b[{fmt}]/{self.extractor}/{self.comp}"


# Competent per-component integer bits (incl. sign) from range audit.
INT_BITS = (5, 6, 6, 7)


def competent_config(total_bits: int, **kw) -> Config:
    return Config("competent", total_bits,
                  tuple(total_bits - i for i in INT_BITS), **kw)


# --------------------------------------------------------------------------
# Integer helpers (competent port)
# --------------------------------------------------------------------------
def round_div(num: np.ndarray, den: int, rounding: str) -> np.ndarray:
    """Integer division with stated rounding. den > 0."""
    if rounding == "trunc":                      # toward zero (C-style)
        return np.trunc(num / den).astype(np.int64)
    # nearest, ties away from zero
    sign = np.sign(num)
    return (sign * ((np.abs(num) + den // 2) // den)).astype(np.int64)


def saturate(Z: np.ndarray, total_bits: int) -> tuple[np.ndarray, int]:
    lo, hi = -(1 << (total_bits - 1)), (1 << (total_bits - 1)) - 1
    clipped = np.clip(Z, lo, hi)
    return clipped, int(np.count_nonzero(clipped != Z))


# --------------------------------------------------------------------------
# Competent fixed-point RK4: state Z (int64, Q format), wide accumulator.
# Derivative scaled by 2^F:  D = f(z) * 2^F,  z = Z / 2^F.
#   D1 = 10 (Z2 - Z1)
#   D2 = round(Z1 Z3 / 2^F) + Z4
#   D3 = 10*2^F - round(Z1 Z2 / 2^F)
#   D4 = round(3 Z2 Z3 / 2^F)
# Stage increments use dt/2 = 1/200 and dt = 1/100 as exact rationals;
# final increment divides the slope sum by 600 (= 6/dt). Nothing except
# the state itself is ever forced into the Q-format range.
# --------------------------------------------------------------------------
def _rescale(v: np.ndarray, from_f: int, to_f: int, rounding: str) -> np.ndarray:
    """Re-express integer v (scaled by 2^from_f) at scale 2^to_f."""
    if to_f >= from_f:
        return v << (to_f - from_f)
    return round_div(v, 1 << (from_f - to_f), rounding)


def deriv_scaled(Z: np.ndarray, cfg: Config) -> np.ndarray:
    """D_j = f_j(z) * 2^F_j with per-component F_j; wide accumulator."""
    F = cfg.fracs
    D = np.empty_like(Z)
    D[:, 0] = P * (_rescale(Z[:, 1], F[1], F[0], cfg.rounding) - Z[:, 0])
    D[:, 1] = (round_div(Z[:, 0] * Z[:, 2], 1 << (F[0] + F[2] - F[1]), cfg.rounding)
               + _rescale(Z[:, 3], F[3], F[1], cfg.rounding))
    D[:, 2] = (Q * (1 << F[2])
               - round_div(Z[:, 0] * Z[:, 1], 1 << (F[0] + F[1] - F[2]), cfg.rounding))
    D[:, 3] = round_div(R * Z[:, 1] * Z[:, 2], 1 << (F[1] + F[2] - F[3]), cfg.rounding)
    return D


def step_competent(Z: np.ndarray, cfg: Config) -> tuple[np.ndarray, int]:
    sat_total = 0
    k1 = deriv_scaled(Z, cfg)
    Zs, s = saturate(Z + round_div(k1, 200, cfg.rounding), cfg.total_bits); sat_total += s
    k2 = deriv_scaled(Zs, cfg)
    Zs, s = saturate(Z + round_div(k2, 200, cfg.rounding), cfg.total_bits); sat_total += s
    k3 = deriv_scaled(Zs, cfg)
    Zs, s = saturate(Z + round_div(k3, 100, cfg.rounding), cfg.total_bits); sat_total += s
    k4 = deriv_scaled(Zs, cfg)
    Zn, s = saturate(Z + round_div(k1 + 2 * k2 + 2 * k3 + k4, 600, cfg.rounding),
                     cfg.total_bits)
    return Zn, sat_total + s


# --------------------------------------------------------------------------
# Naive saturating port (control arm): replicates Phase-2 semantics.
# Every intermediate, including derivatives, slope and dt constants, is
# floored and clipped to the Q-format range. Kept ONLY as a control.
# --------------------------------------------------------------------------
def _q_naive(v: np.ndarray, cfg: Config) -> np.ndarray:
    assert len(set(cfg.fracs)) == 1, "naive control is uniform-format only"
    scale = float(1 << cfg.fracs[0])
    lo, hi = -(1 << (cfg.total_bits - 1)), (1 << (cfg.total_bits - 1)) - 1
    return np.clip(np.floor(v * scale), lo, hi) / scale


def _f_naive(z: np.ndarray, cfg: Config) -> np.ndarray:
    q = lambda v: _q_naive(v, cfg)
    return np.stack([
        q(P * q(z[:, 1] - z[:, 0])),
        q(q(z[:, 0] * z[:, 2]) + z[:, 3]),
        q(Q - q(z[:, 0] * z[:, 1])),
        q(R * q(z[:, 1] * z[:, 2])),
    ], axis=1)


def step_naive(z: np.ndarray, cfg: Config) -> np.ndarray:
    q = lambda v: _q_naive(v, cfg)
    dt = q(np.array(0.01)); h = q(np.array(0.005)); s = q(np.array(0.01 / 6.0))
    k1 = _f_naive(z, cfg)
    k2 = _f_naive(q(z + q(h * k1)), cfg)
    k3 = _f_naive(q(z + q(h * k2)), cfg)
    k4 = _f_naive(q(z + q(dt * k3)), cfg)
    slope = q(k1 + q(2.0 * k2) + q(2.0 * k3) + k4)
    return q(z + q(s * slope))


# --------------------------------------------------------------------------
# Float ports
# --------------------------------------------------------------------------
def _f_float(z: np.ndarray) -> np.ndarray:
    return np.stack([
        P * (z[:, 1] - z[:, 0]),
        z[:, 0] * z[:, 2] + z[:, 3],
        Q - z[:, 0] * z[:, 1],
        R * z[:, 1] * z[:, 2],
    ], axis=1)


def step_float(z: np.ndarray, cfg: Config) -> np.ndarray:
    dt = 0.01
    k1 = _f_float(z); k2 = _f_float(z + dt / 2 * k1)
    k3 = _f_float(z + dt / 2 * k2); k4 = _f_float(z + dt * k3)
    zn = z + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    if cfg.port == "float32":
        zn = zn.astype(np.float32).astype(np.float64)
    return zn


# --------------------------------------------------------------------------
# Compensation (integer state domain, SIMULTANEOUS update, frozen here).
# 'scxf' = state-coupled XOR feedback (no rotation exists; do not call it
# bit-rotation). 'counter' = counter terms only. 'state' = coupling only.
# 'naive' = Phase-2 C1 pattern. Applied after the RK4 update; the result
# feeds the next step, so decryptor must replicate step index exactly.
# --------------------------------------------------------------------------
def compensate(Z: np.ndarray, cfg: Config, step_idx: int) -> np.ndarray:
    if cfg.comp == "none":
        return Z
    tb, Bp = cfg.total_bits, cfg.pert_bits
    mask = (1 << tb) - 1
    pert_mask = (1 << Bp) - 1
    U = (Z & mask).astype(np.int64)              # unsigned register view
    if cfg.comp == "naive":
        if step_idx % 4 == 0:
            pert = ((step_idx // 4) * 5 + 1) & 0x07
            U = U.copy()
            U[:, 0] ^= pert
            U[:, 1] ^= (pert << 1) | 1
    else:
        mix = np.empty_like(U)
        for j in range(4):
            a, b, c = U[:, (j + 1) % 4], U[:, (j + 2) % 4], U[:, (j + 3) % 4]
            state_part = (a >> 3) ^ (b << 2) ^ (c >> 1)
            counter_part = step_idx * (2 * j + 1)
            if cfg.comp == "counter":
                mix[:, j] = counter_part & pert_mask
            elif cfg.comp == "state":
                mix[:, j] = state_part & pert_mask
            elif cfg.comp == "scxf":
                mix[:, j] = (state_part ^ counter_part) & pert_mask
            else:
                raise ValueError(cfg.comp)
        U = U ^ mix
    sign = 1 << (tb - 1)
    S = (U ^ sign) - sign                        # back to signed
    return np.clip(S, -sign, sign - 1)


# --------------------------------------------------------------------------
# Extractors. Same extractor across tiers within an experiment arm.
# Input: integer state Z (fixed) or float state z. Output bytes (n,4).
# --------------------------------------------------------------------------
def extract_bytes(state: np.ndarray, cfg: Config) -> np.ndarray:
    if cfg.port in ("float64", "float32"):
        frac = np.abs(state) - np.floor(np.abs(state))
        if cfg.extractor == "magnification":
            return (np.floor(frac * 1e15).astype(np.int64) & 0xFF).astype(np.uint8)
        if cfg.extractor == "frac_top8":
            return np.floor(frac * 256).astype(np.uint8)
        raise ValueError(f"{cfg.extractor} needs integer state")
    Z = state.astype(np.int64)
    masks = cfg.scales - 1
    frac_int = np.abs(Z) & masks                 # fractional bits of |z|
    if cfg.extractor == "magnification":
        # exact integer form of floor(frac * 10^15) mod 256, frac = m/2^F_j
        return ((frac_int * (10 ** 15) // cfg.scales) & 0xFF).astype(np.uint8)
    if cfg.extractor == "frac_top8":
        out = np.empty_like(frac_int, dtype=np.uint8)
        for j, F in enumerate(cfg.fracs):
            out[:, j] = (frac_int[:, j] >> (F - 8)) if F >= 8 else (frac_int[:, j] << (8 - F))
        return out
    if cfg.extractor == "bitfold_frac":
        r = frac_int
        return ((r & 0xFF) ^ ((r >> 4) & 0xFF) ^ ((r >> 8) & 0xFF)).astype(np.uint8)
    if cfg.extractor == "bitfold_full":
        r = np.abs(Z)
        out = np.empty_like(r, dtype=np.uint8)
        for j in range(4):
            out[:, j] = (r[:, j] ^ (r[:, j] >> 4) ^
                         (r[:, (j + 1) % 4] >> 2) ^
                         (r[:, (j + 2) % 4] << 1)) & 0xFF
        return out
    raise ValueError(cfg.extractor)


def extractor_alphabet(cfg: Config) -> tuple:
    """Distinct bytes per component the extractor can produce (exact)."""
    if cfg.port in ("float64", "float32"):
        return (256,) * 4
    out = []
    for j, F in enumerate(cfg.fracs):
        if cfg.extractor == "bitfold_full":
            vals = np.arange(1 << cfg.total_bits, dtype=np.int64)
            Z = np.zeros((len(vals), 4), dtype=np.int64)
            Z[:, j] = vals
        else:
            Z = np.zeros((1 << F, 4), dtype=np.int64)
            Z[:, j] = np.arange(1 << F, dtype=np.int64)
        out.append(len(np.unique(extract_bytes(Z, cfg)[:, j])))
    return tuple(out)


# --------------------------------------------------------------------------
# Trajectory generation + diagnostics
# --------------------------------------------------------------------------
def init_state(z0: np.ndarray, cfg: Config) -> np.ndarray:
    if cfg.port in ("float64", "float32"):
        z = z0.astype(np.float64)
        return z.astype(np.float32).astype(np.float64) if cfg.port == "float32" else z
    Z = np.floor(z0 * cfg.scales).astype(np.int64)
    Z, _ = saturate(Z, cfg.total_bits)
    return Z


def generate(z0: np.ndarray, cfg: Config, warmup: int, steps: int):
    """Returns (states float view (steps,n,4), bytes (steps,n,4), sat_count)."""
    state = init_state(z0, cfg)
    sat = 0
    states = np.empty((steps,) + z0.shape, dtype=np.float64)
    byt = np.empty((steps,) + z0.shape, dtype=np.uint8)
    for i in range(warmup + steps):
        if cfg.port == "competent":
            state, s = step_competent(state, cfg); sat += s
            state = compensate(state, cfg, i)
        elif cfg.port == "naive":
            z = step_naive(state / cfg.scales, cfg)
            state = np.round(z * cfg.scales).astype(np.int64)
            state = compensate(state, cfg, i)
        else:
            state = step_float(state, cfg)
        if i >= warmup:
            j = i - warmup
            states[j] = state / cfg.scales if cfg.port in ("naive", "competent") else state
            byt[j] = extract_bytes(state, cfg)
    return states, byt, sat


def cycle_info(z0_row: np.ndarray, cfg: Config, horizon: int = 50_000):
    """Exact transient/cycle via hashing. Compensated configs include the
    counter phase (step mod 2^Bp) in the key, since the system is forced.
    Returns (transient, cycle_length) or (None, None) if none in horizon."""
    state = init_state(z0_row[None, :], cfg)
    seen: dict = {}
    for i in range(horizon):
        key = tuple(state[0].tolist())
        if cfg.comp != "none":
            key = key + (i % (1 << cfg.pert_bits),)
        if key in seen:
            return seen[key], i - seen[key]
        seen[key] = i
        if cfg.port == "competent":
            state, _ = step_competent(state, cfg)
            state = compensate(state, cfg, i)
        elif cfg.port == "naive":
            z = step_naive(state / cfg.scales, cfg)
            state = np.round(z * cfg.scales).astype(np.int64)
            state = compensate(state, cfg, i)
        else:
            state = step_float(state, cfg)
    return None, None


def shannon_entropy_bytes(b: np.ndarray) -> float:
    hist = np.bincount(b.ravel(), minlength=256).astype(np.float64)
    p = hist[hist > 0] / hist.sum()
    return float(-np.sum(p * np.log2(p)))


# --------------------------------------------------------------------------
# Self-tests: cheap checks fail first
# --------------------------------------------------------------------------
def self_test() -> None:
    # 1. Extractor alphabets (the identity that manufactured old KS entropy)
    assert extractor_alphabet(Config("naive", 16, 11, extractor="magnification")) == (16,) * 4
    assert extractor_alphabet(Config("naive", 12, 7, extractor="magnification")) == (1,) * 4
    assert extractor_alphabet(competent_config(16, extractor="frac_top8")) == (256,) * 4
    # competent 16-bit fracs (11,10,10,9): magnification alphabets differ
    assert extractor_alphabet(competent_config(16, extractor="magnification")) == (16, 8, 8, 4)
    # 2. Naive 12-bit identity (dt/6 -> 0); competent 12-bit moves
    z0 = np.array([[1.123, 1.988, 0.543, 0.247]])
    cfg_n = Config("naive", 12, 7)
    Zn = init_state(z0, cfg_n)
    assert np.array_equal(compensate(Zn, cfg_n, 0), Zn)
    st, _, _ = generate(z0, cfg_n, warmup=0, steps=5)
    assert np.all(st == st[0]), "naive Q5.7 should be frozen"
    cfg_c = competent_config(12)
    st, _, _ = generate(z0, cfg_c, warmup=0, steps=5)
    assert not np.all(st == st[0]), "competent 12-bit must move (rational dt)"
    # 3. Competent 24-bit per-component tracks float64 over short horizon
    a, _, _ = generate(z0, Config("float64"), warmup=0, steps=200)
    b, _, _ = generate(z0, competent_config(24), warmup=0, steps=200)
    err = np.max(np.abs(a - b))
    assert err < 0.05, f"competent 24-bit drift too large: {err}"
    # 4. Compensation is deterministic and simultaneous
    Z = np.array([[1000, -2000, 3000, -4000]], dtype=np.int64)
    cfg_s = Config("competent", 16, 11, comp="scxf", pert_bits=9)
    assert np.array_equal(compensate(Z, cfg_s, 7), compensate(Z, cfg_s, 7))
    print(f"self-test OK (competent 24-bit per-component vs float64 max err over 200 steps: {err:.2e})")


def smoke(n_seeds: int = 3, steps: int = 2_000, horizon: int = 2_000,
          out_csv: str | None = None) -> None:
    print(f"python {sys.version.split()[0]} | numpy {np.__version__} | {platform.platform()}")
    print("SMOKE ONLY: synthetic seed set, driver level, not paper results.")
    rng = np.random.default_rng(2026)
    # valid key box around reference z0=(1,1,0,0); old [0.5,5)^4 seeds invalid
    seeds = rng.uniform([0.5, 0.5, -0.5, -0.5], [1.5, 1.5, 0.5, 0.5],
                        size=(n_seeds, 4))
    rows = []
    for port in ("float64", "float32", "naive", "competent"):
        for tb in (24, 16, 12, 8):
            if port in ("float64", "float32") and tb != 24:
                continue
            for extractor in ("magnification", "frac_top8"):
                if port == "competent":
                    cfg = competent_config(tb, extractor=extractor)
                elif port == "naive":
                    cfg = Config(port, tb, tb - 5, extractor=extractor)
                else:
                    cfg = Config(port, extractor=extractor)
                states, byt, sat = generate(seeds, cfg, warmup=5000, steps=steps)
                cyc = [cycle_info(seeds[k], cfg, horizon) for k in range(n_seeds)]
                n_cyc = sum(1 for _, lam in cyc if lam is not None)
                row = {
                    "config": cfg.label(),
                    "alphabet": extractor_alphabet(cfg),
                    "ks_entropy_pooled": round(shannon_entropy_bytes(byt), 4),
                    "cycles_in_horizon": f"{n_cyc}/{n_seeds}",
                    "saturations": sat,
                    "state_absmax": round(float(np.max(np.abs(states))), 3),
                }
                rows.append(row)
                print(row)
    if out_csv:
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print(f"wrote {out_csv}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="run small driver smoke table")
    ap.add_argument("--out", default=None, help="optional CSV path for smoke rows")
    args = ap.parse_args()
    self_test()
    if args.smoke:
        smoke(out_csv=args.out)
