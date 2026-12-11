"""Reference for Hoelscher et al., Quantum Sci. Technol. 11 (2026) 025029, from the page images only.

Element: Eqs. A1-A2 (pdf p.20), K^el = E/(1-nu^2) K0; node order of the element (A3, Fig. 1a, Fig. 18):
  1 top-left, 2 bottom-left, 3 top-right, 4 bottom-right; dofs (u_{2i-1}, u_{2i}) = (horizontal, vertical).
Global order (Fig. 1b, p.4 / pdf p.5): nodes counted column-wise top->bottom, then left->right;
  horizontal before vertical.  n_DoF = 2(nx+1)(ny+1) (Eq. 5).
Assembly: K = sum_e x_e K~el(e) (Eq. 7), all x_e = 1 for the full design.
Supports (Fig. 2, Sec. 4 p.15, Eq. 30, Fig. 10): horizontal dofs of all left-boundary nodes and the vertical dof
  of the bottom-right corner are fixed; "enforced by removing the corresponding rows and columns from K" (p.4).
Material: E = 1.0, nu = 0.3 (p.15 / pdf p.16).
"""
from fractions import Fraction as F
import numpy as np


def k_params(nu):
    return {1: F(1, 2) - nu / 6, 2: -F(1, 8) - nu / 8, 3: nu / 6, 4: -F(1, 8) + 3 * nu / 8,
            5: -F(1, 4) - nu / 12, 6: F(1, 8) - 3 * nu / 8, 7: -F(1, 4) + nu / 12, 8: F(1, 8) + nu / 8}


A2_PATTERN = [
    [1, 2, 3, 4, 5, 6, 7, 8],
    [2, 1, 6, 5, 4, 3, 8, 7],
    [3, 6, 1, 8, 7, 2, 5, 4],
    [4, 5, 8, 1, 2, 7, 6, 3],
    [5, 4, 7, 2, 1, 8, 3, 6],
    [6, 3, 2, 7, 8, 1, 4, 5],
    [7, 8, 5, 6, 3, 4, 1, 2],
    [8, 7, 4, 3, 6, 5, 2, 1],
]


def kel_A2(E=F(1), nu=F(3, 10)):
    k = k_params(nu)
    return np.array([[E / (1 - nu ** 2) * k[A2_PATTERN[i][j]] for j in range(8)] for i in range(8)], dtype=object)


def kel_A9(E=1.0, nu=0.3, l=1.0):
    """Eqs. A3-A9 by 2x2 Gauss (exact for the bilinear element)."""
    nodes = [(-1, 1), (-1, -1), (1, 1), (1, -1)]  # A3
    D = E / (1 - nu ** 2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])  # A8
    g = 1 / np.sqrt(3)
    K = np.zeros((8, 8))
    for xi in (-g, g):
        for eta in (-g, g):
            B = np.zeros((3, 8))
            for i, (xi_i, eta_i) in enumerate(nodes):
                dNdxi = xi_i * (1 + eta_i * eta) / 4    # A5
                dNdeta = (1 + xi_i * xi) * eta_i / 4
                dx, dy = 2 / l * dNdxi, 2 / l * dNdeta  # A6
                B[0, 2 * i] = dx; B[1, 2 * i + 1] = dy; B[2, 2 * i] = dy; B[2, 2 * i + 1] = dx  # A7
            K += B.T @ D @ B * (l ** 2 / 4)  # A9, |J| = l^2/4
    return K


def node_index(cx, r, ny):
    """Fig. 1b: column cx = 0..nx (left->right), row r = 0..ny from the TOP; column-wise numbering."""
    return cx * (ny + 1) + r


def assemble(nx, ny, kel):
    n = 2 * (nx + 1) * (ny + 1)
    K = np.zeros((n, n), dtype=kel.dtype)
    if kel.dtype == object:
        K[:] = F(0)
    for ex in range(nx):            # element column (left->right)
        for ey in range(ny):        # element row from the top
            # element-local nodes (A3): TL, BL, TR, BR
            loc = [node_index(ex, ey, ny), node_index(ex, ey + 1, ny),
                   node_index(ex + 1, ey, ny), node_index(ex + 1, ey + 1, ny)]
            dofs = [2 * nd + c for nd in loc for c in (0, 1)]
            for a in range(8):
                for b in range(8):
                    K[dofs[a], dofs[b]] += kel[a, b]
    return K


def fixed_dofs(nx, ny):
    fx = [2 * node_index(0, r, ny) for r in range(ny + 1)]        # horizontal dofs, left boundary
    fx.append(2 * node_index(nx, ny, ny) + 1)                      # vertical dof, bottom-right corner
    return sorted(fx)


def mbb(nx, ny, kel):
    K = assemble(nx, ny, kel)
    fixed = fixed_dofs(nx, ny)
    free = [i for i in range(K.shape[0]) if i not in fixed]
    Kred = K[np.ix_(free, free)]
    Kproj = K.copy()
    for i in fixed:
        Kproj[i, :] = 0
        Kproj[:, i] = 0
    return K, Kred, Kproj, fixed, free
