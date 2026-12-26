# Finite-precision degradation of a four-dimensional chaotic driver

Code and results supporting the manuscript submitted to *Chaos, Solitons & Fractals*:
"Finite-precision degradation of a four-dimensional chaotic driver: implementation semantics, extractor identities, and ciphertext-metric masking" by Tauqeer Ahmed.

## Headline results
- Competent 16-bit fixed-point port remains dynamically healthy (0/30 cycles, keystream entropy 7.9778 bits/byte).
- Published magnification extractor collapses algebraically to a (16, 8, 8, 4) alphabet (entropy 3.4892, pooled cap 4 bits).
- Genuine dynamical collapse at 12 bits (30/30 cycles, dominant period 2262).
- Ciphertext entropy 7.9990-7.9992 and NPCR 97.28-99.45% persist for collapsed drivers: ciphertext-metric masking.
- Raw keystream biased in NIST SP 800-22 even in float64. No security or NIST-compliance claim is made.

## Layout
- `src/` experiment and figure scripts
- `results/` per-key results
- `figures/` manuscript figures (PDF)

## Licence
MIT. See LICENSE.
