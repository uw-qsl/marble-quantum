"""The Python form of eval/programs/lbm_advection_diffusion_equilibrium_d2q5.mb (its header gives the source)."""
import marble_quantum as marble


@marble.program
def lbm_advection_diffusion_equilibrium_d2q5(ux: marble.Number, uy: marble.Number):
    cx = [0, 1, 0, -1, 0]
    cy = [0, 0, 1, 0, -1]
    w = [1/3, 1/6, 1/6, 1/6, 1/6]
    return [[w[a] * (1 + 3 * (cx[a] * ux + cy[a] * uy)) for b in range(1)] for a in range(5)]
