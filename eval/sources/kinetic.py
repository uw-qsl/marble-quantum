"""Reference for row 67, from Su, Berry, Wiebe, Rubin, Babbush, PRX Quantum 2, 040332 (2021), arXiv v3 PDF.

Read from rendered pages:
  Eq. (6) PDF p. 5: k_p = 2 pi p / Omega^(1/3), p in G = [-(N^(1/3) - 1)/2, (N^(1/3) - 1)/2]^3 subset Z^3 (centered).
  Eq. (10) PDF p. 7: T = sum_{i=1}^eta sum_{p in G} ||k_p||^2 / 2 |p><p|_i.
  Eq. (21) PDF p. 9: T = 2 pi^2 / Omega^(2/3) sum_j sum_{p in G} sum_{w in x,y,z} sum_{r,s=0}^{n_p - 2} 2^(r+s) p_{w,r} p_{w,s} |p><p|_j
  Eq. (22): n_p = ceil(log(N^(1/3) + 1)) qubits per component, "signed binary representation"; p_{w,r} = bit r of
            component w (bits 0..n_p-2 = magnitude; bit n_p-1 = sign).
So on a register of eta * 3 * n_p qubits: T = (2 pi^2 / Omega^(2/3)) sum_{j,w} |p_{j,w}|^2, diagonal, independent of the
sign bits (the "-0" pattern also gets 0). With Omega^(1/3) = 2 pi: T = 1/2 sum_{j,w} p_{j,w}^2.
Grid: per component the values -(2^(n_p-1) - 1) .. 2^(n_p-1) - 1, i.e. N^(1/3) = 2^n_p - 1 (the largest grid with this n_p).
Reference layout: component c (c = 0 .. 3 eta - 1) in bits [n_p c, n_p (c + 1)) of the index, sign = top bit.
"""
from fractions import Fraction as F
import math


def component_values(np_bits):
    """value of each n_p-bit sign-magnitude pattern (top bit sign)."""
    out = []
    for v in range(2 ** np_bits):
        mag = v & ((1 << (np_bits - 1)) - 1)
        sign = (v >> (np_bits - 1)) & 1
        out.append(-mag if sign else mag)
    return out


def T_diag(np_bits, eta, prefactor):
    """diagonal of T: prefactor * sum of squared components (prefactor = 2 pi^2 / Omega^(2/3))."""
    vals = component_values(np_bits)
    ncomp = 3 * eta
    diag = []
    for idx in range(2 ** (np_bits * ncomp)):
        s = 0
        for c in range(ncomp):
            s += vals[(idx >> (np_bits * c)) & ((1 << np_bits) - 1)] ** 2
        diag.append(prefactor * s)
    return diag


def prefactor_for_side(side):
    """2 pi^2 / Omega^(2/3) with Omega^(1/3) = side; exact 1/2 for side = 2 pi."""
    if side == '2pi':
        return F(1, 2)
    return 2 * math.pi ** 2 / side ** 2
