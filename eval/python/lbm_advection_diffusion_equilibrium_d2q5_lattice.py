"""The Python form of eval/programs/lbm_advection_diffusion_equilibrium_d2q5_lattice.mb (its header gives the source)."""
import marble_quantum as marble


@marble.program
def lbm_advection_diffusion_equilibrium_d2q5_lattice(n: marble.Size, ux: marble.Number, uy: marble.Number):
    cx = [0, 1, 0, -1, 0]
    cy = [0, 0, 1, 0, -1]
    w = [1/3, 1/6, 1/6, 1/6, 1/6]
    block = marble.Matrix([[w[a] * (1 + 3 * (cx[a] * ux + cy[a] * uy)) for b in range(1)] for a in range(5)])
    return marble.kron(marble.Matrix([[(i == j) for j in range(2 ** n)] for i in range(2 ** n)]), block)
