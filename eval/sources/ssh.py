"""Reference for row 54, written from Lee & Kanno (QCE 2025) before reading the .mb body.

Paper (PDF page 5 = printed 2174), Eq. (6), with x, y in Z_N, N = 2^n, 0-based
(PDF page 4: O_F |x,0> = |x, x-1>, modulo 2^n, circulant; PDF page 3, Eq. (4)):
  H^orig_xy = k1        (x even, x - y = +1)
            = k1        (x odd,  x - y = -1)
            = -(k1+k2)  (x = y)
            = k2        (x odd,  x - y = +1)
            = k2        (x even, x - y = -1)
            = 0 otherwise
Target matrix: H = (1/k2) [H^orig + (k1 + k2) I].
So the bond (x, x+1 mod N) has weight 1 when x is even and k1/k2 when x is odd
(the wrap bond (N-1, 0) has N-1 odd, so weight k1/k2). Diagonal 0.
"""
from fractions import Fraction as F
import numpy as np


def paper_H_orig(N, k1, k2):
    # Eq. (6) case by case; the entries for x - y = +1 and x - y = -1 (mod N) are ADDED, as in the
    # equation of motion m x_i'' = k(x_{i+1} - x_i) - k'(x_i - x_{i-1}) (PDF p. 5), which matters only at
    # N = 2, where both cases name the same entry (a 2-ring has two springs between the same masses).
    H = np.full((N, N), F(0), dtype=object)
    for x in range(N):
        H[x, x] += -(k1 + k2)
        H[x, (x - 1) % N] += k1 if x % 2 == 0 else k2   # x - y = +1
        H[x, (x + 1) % N] += k1 if x % 2 == 1 else k2   # x - y = -1
    return H


def paper_target(N, k1, k2):
    H = paper_H_orig(N, F(k1), F(k2))
    for i in range(N):
        H[i, i] += F(k1) + F(k2)
    return (H / F(k2)).astype(object)


if __name__ == '__main__':
    print(paper_target(4, 1, 2))
