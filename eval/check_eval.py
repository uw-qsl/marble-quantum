"""Check every program of the evaluation corpus against its hand-written reference matrix (oracles.py) at small sizes,
through the front end's denotation, and print sigma1 at those sizes.

usage: python3 check_eval.py FRONTEND_DIR [name ...]
       python3 check_eval.py FRONTEND_DIR --lo [name ...]   (check_lo.py: the certificate's gates)
FRONTEND_DIR is the front end's folder (the one holding the `marble` package)."""
import sys, time
from fractions import Fraction as Fr
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import oracles as O

def F(x):
    return Fr(x)

# name: (consts, [param sets], oracle(params, consts))
C_BGK = {'omega': F('1')}
RUNS = {
    'lbm_d3q27_moment_collision': ({}, [{}], lambda p, c: O.moment_collision()),
    'lbm_d3q27_moment_collision_lattice': ({}, [{'n': 1}, {'n': 2}], lambda p, c: np.kron(np.eye(2 ** p['n']), O.moment_collision())),
    'lbm_d3q27_quadratic': ({}, [{}], lambda p, c: O.quadratic('d3q27_quarter', -3.0, 1.0)),
    'lbm_d3q27_quadratic_tiled': ({}, [{}], lambda p, c: np.kron(O.quadratic('d3q27_quarter', -3.0, 1.0), np.ones((1, 27)))),
    'lbm_bgk_collision_d2q9': ({'omega': F('3/2')}, [{}], lambda p, c: O.bgk('d2q9', float(c['omega']))),
    'lbm_bgk_collision_d3q15': ({'omega': F('3/2')}, [{}], lambda p, c: O.bgk('d3q15', float(c['omega']))),
    'lbm_bgk_collision_d3q19': ({'omega': F('3/2')}, [{}], lambda p, c: O.bgk('d3q19', float(c['omega']))),
    'lbm_bgk_collision_d3q27': ({'omega': F('3/2')}, [{}], lambda p, c: O.bgk('d3q27_digits', float(c['omega']))),
    'lbm_carleman_second_order_d2q9': ({'omega': F('3/2')}, [{}], lambda p, c: O.carleman_second_order(float(c['omega']))),
    'lbm_quadratic_collision_d2q9': ({}, [{}], lambda p, c: O.quadratic('d2q9', 4.5, -1.5)),
    'lbm_advection_diffusion_equilibrium_d2q5': ({'ux': F('1/10'), 'uy': F('-1/5')}, [{}],
                                                 lambda p, c: O.equilibrium_d2q5(float(c['ux']), float(c['uy']))),
    'lbm_d2q9_carleman_time_marching': ({'omega': F('5/4'), 'h': F('1/2')}, [{'n': 1, 'nt': 2}, {'n': 1, 'nt': 3}, {'n': 2, 'nt': 1}],
                                        lambda p, c: O.carleman_time_marching(p['n'], p['nt'], float(c['omega']), float(c['h']))),
    'fem_q4_poisson_periodic': ({}, [{'n': 1}, {'n': 2}, {'n': 3}],
                                lambda p, c: O.assemble_periodic(2 ** p['n'], O.Q1, O.Q1_CORNERS, 1)),
    'fem_q4_poisson_periodic_inclusion': ({}, [{'n': 1}, {'n': 2}, {'n': 3}],
                                          lambda p, c: O.assemble_periodic(2 ** p['n'], O.Q1, O.Q1_CORNERS, 1, O.inclusion(2 ** p['n']))),
    'fem_q4_elasticity_periodic': ({}, [{'n': 1}, {'n': 2}, {'n': 3}],
                                   lambda p, c: O.assemble_periodic(2 ** p['n'], O.KE, O.KE_CORNERS, 2)),
    'fem_q4_elasticity_periodic_inclusion': ({}, [{'n': 1}, {'n': 2}, {'n': 3}],
                                             lambda p, c: O.assemble_periodic(2 ** p['n'], O.KE, O.KE_CORNERS, 2, O.inclusion(2 ** p['n']))),
    'fem_q4_elasticity_beam': ({}, [{'m': 1}, {'m': 2}, {'m': 3}, {'m': 5}], lambda p, c: O.beam(p['m'])),
    'advection_diffusion_periodic': ({'a': F(4), 'b': F(1)}, [{'n': 0}, {'n': 1}, {'n': 2}, {'n': 3}],
                                     lambda p, c: O.periodic_stencil(2 ** p['n'], {-1: float(c['a'] / 2 + c['b']), 0: float(-2 * c['b']),
                                                                    1: float(c['b'] - c['a'] / 2)})),
    'advection_diffusion_periodic_unit_interval': ({'a': F(4), 'b': F(1)}, [{'n': 1}, {'n': 2}, {'n': 3}],
        lambda p, c: O.periodic_stencil(2 ** p['n'], {-1: float(c['a'] * 2 ** p['n'] / 2 + c['b'] * 4 ** p['n']),
                                                       0: float(-2 * c['b'] * 4 ** p['n']),
                                                       1: float(c['b'] * 4 ** p['n'] - c['a'] * 2 ** p['n'] / 2)})),
    'first_derivative_order4_periodic': ({}, [{'n': 1}, {'n': 2}, {'n': 3}],
        lambda p, c: O.periodic_stencil(2 ** p['n'], {1: 2/3, -1: -2/3, 2: -1/12, -2: 1/12})),
    'first_derivative_order6_periodic': ({}, [{'n': 1}, {'n': 2}, {'n': 3}],
        lambda p, c: O.periodic_stencil(2 ** p['n'], {1: 3/4, -1: -3/4, 2: -3/20, -2: 3/20, 3: 1/60, -3: -1/60})),
    'first_derivative_order4_unit_interval': ({}, [{'n': 2}, {'n': 3}],
        lambda p, c: 2 ** p['n'] * O.periodic_stencil(2 ** p['n'], {1: 2/3, -1: -2/3, 2: -1/12, -2: 1/12})),
    'first_derivative_order6_unit_interval': ({}, [{'n': 2}, {'n': 3}],
        lambda p, c: 2 ** p['n'] * O.periodic_stencil(2 ** p['n'], {1: 3/4, -1: -3/4, 2: -3/20, -2: 3/20, 3: 1/60, -3: -1/60})),
    'laplacian_periodic_3d': ({}, [{'n': 1}, {'n': 2}], lambda p, c: O.laplacian_3d(2 ** p['n'])),
    'second_derivative_order4_periodic': ({}, [{'n': 1}, {'n': 2}, {'n': 3}],
        lambda p, c: O.periodic_stencil(2 ** p['n'], {0: -5/2, 1: 4/3, -1: 4/3, 2: -1/12, -2: -1/12})),
    'laplacian_periodic_unit_interval': ({}, [{'n': 1}, {'n': 2}, {'n': 3}],
        lambda p, c: 4 ** p['n'] * O.periodic_stencil(2 ** p['n'], {1: 1.0, 0: -2.0, -1: 1.0})),
    'black_scholes_log_price': ({'sigma': F('1/5'), 'r': F('1/20')}, [{'N': 3}, {'N': 5}, {'N': 8}],
        lambda p, c: O.truncated_stencil(p['N'], {
            1: float(c['sigma'] ** 2 * p['N'] ** 2 / 2 + (c['r'] - c['sigma'] ** 2 / 2) * p['N'] / 2),
            0: float(-(c['sigma'] ** 2 * p['N'] ** 2 + c['r'])),
            -1: float(c['sigma'] ** 2 * p['N'] ** 2 / 2 - (c['r'] - c['sigma'] ** 2 / 2) * p['N'] / 2)})),
    'ssh_chain_periodic': ({'v': F(1), 'w': F('1/2')}, [{'n': 1}, {'n': 2}, {'n': 3}], lambda p, c: O.ssh(p['n'], float(c['v']), float(c['w']))),
    'schwinger_hopping_links': ({'x': F('5/2')}, [{'N': 2}, {'N': 3}], lambda p, c: O.schwinger_hopping(p['N'], float(c['x']))),
    'pairing_levels': ({}, [{'m': 1}, {'m': 2}, {'m': 3}], lambda p, c: O.pairing(p['m'])),
    'tfim_ring': ({'J': F(1), 'h': F('3/4')}, [{'n': 3}, {'n': 4}, {'n': 6}], lambda p, c: O.tfim_ring(p['n'], float(c['J']), float(c['h']))),
    'tfim_torus': ({'J': F(1), 'h': F('3/4')}, [{'L': 2}, {'L': 3}], lambda p, c: O.tfim_torus(p['L'], float(c['J']), float(c['h']))),
    'j1j2_heisenberg_torus': ({'J1': F(1), 'J2': F('1/2')}, [{'L': 2}, {'L': 3}], lambda p, c: O.j1j2_torus(p['L'], float(c['J1']), float(c['J2']))),
    'hubbard_torus_majorana': ({'t': F(1), 'u': F(4)}, [{'L': 1}, {'L': 2}],
                               lambda p, c: O.hubbard_majorana(p['L'], float(c['t']), float(c['u']))),
    'kinetic_first_quantized': ({}, [{'np': 2}], lambda p, c: O.kinetic(p['np'])),
    'queue_mm1': ({'lam': F(1), 'mu': F('3/2')}, [{'b': 1}, {'b': 2}, {'b': 4}],
                  lambda p, c: O.generator(1, 2 ** p['b'], [(float(c['lam']), [1], [(0, 'ltmax')]),
                                                            (float(c['mu']), [-1], [(0, 'gt0')])])),
    'queue_tandem2_blocking': ({'lam': F(1), 'mu1': F('6/5'), 'mu2': F('9/10')}, [{'b': 1}, {'b': 2}, {'b': 3}],
        lambda p, c: O.generator(2, 2 ** p['b'], [(float(c['lam']), [1, 0], [(0, 'ltmax')]),
                                                  (float(c['mu1']), [-1, 1], [(0, 'gt0'), (1, 'ltmax')]),
                                                  (float(c['mu2']), [0, -1], [(1, 'gt0')])])),
    'queue_jackson3': ({'lam': F(1), 'r12': F('4/5'), 'r13': F('2/5'), 'r23': F('7/10'), 'r3': F('1/2'), 'r31': F('3/10')},
        [{'b': 1}, {'b': 2}],
        lambda p, c: O.generator(3, 2 ** p['b'], [(float(c['lam']), [1, 0, 0], [(0, 'ltmax')]),
                                                  (float(c['r12']), [-1, 1, 0], [(0, 'gt0'), (1, 'ltmax')]),
                                                  (float(c['r13']), [-1, 0, 1], [(0, 'gt0'), (2, 'ltmax')]),
                                                  (float(c['r23']), [0, -1, 1], [(1, 'gt0'), (2, 'ltmax')]),
                                                  (float(c['r3']), [0, 0, -1], [(2, 'gt0')]),
                                                  (float(c['r31']), [1, 0, -1], [(2, 'gt0'), (0, 'ltmax')])])),
    'queue_erlang3': ({'lam': F('4/5')}, [{'b': 1}, {'b': 2}, {'b': 4}],
                      lambda p, c: O.phase_queue(2 ** p['b'], float(c['lam']), [3, 3, 3], [1, 1, 0])),
    'queue_coxian3': ({'lam': F('4/5')}, [{'b': 1}, {'b': 2}, {'b': 4}],
                      lambda p, c: O.phase_queue(2 ** p['b'], float(c['lam']), [4, 1.5, 0.7], [0.6, 0.3, 0])),
    'tasep_ring': ({'p': F(1)}, [{'L': 3}, {'L': 4}, {'L': 6}], lambda p, c: O.tasep(p['L'], float(c['p']))),
    'sis_ring': ({'delta': F(1), 'lam': F('7/10')}, [{'L': 3}, {'L': 4}, {'L': 6}], lambda p, c: O.sis(p['L'], float(c['delta']), float(c['lam']))),
}
REFUSED = {'heisenberg_random_field': 'table-size', 'syk_q4': 'table-size'}

# Run R00, first: the third-order Carleman matrix of the lattice Boltzmann method. The D1Q3 program is evaluated whole;
# the D3Q27 programs (3 * (27 * 8^n)^3 rows) are type-checked, and their blocks S, f1, f2, f3 are checked as
# definitions (the program cut at its "# the result" line, followed by the definition's name). All three share one
# assembly text, so the D1Q3 check covers the assembly.
def _carleman_dense(p, c):
    return O.carleman_embedded('d1q3', p['n'], float(c['tau']))

def _blocks(name, which):
    def oracle(p, c):
        tau = float(c.get('tau', 1))
        S, F1, F2, F3, N = O.carleman_grid_blocks(name, p['n'], tau)
        if which == 'S': return S
        if which == 'f1': return F1
        r, col, v = F2 if which == 'f2' else F3
        M = np.zeros((N, N ** (2 if which == 'f2' else 3))); M[r, col] = v
        return M
    return oracle

CARLEMAN = {'lbm_d1q3_carleman': ({'tau': F('3/5')}, [{'n': 1}, {'n': 2}], _carleman_dense)}
CARLEMAN_TYPED = {
    'lbm_d3q27_carleman': ({'tau': F('3/5')}, [('S', {'n': 1}), ('S', {'n': 2}), ('f1', {'n': 0}), ('f1', {'n': 1}), ('f2', {'n': 0}), ('f2', {'n': 1}),
                                             ('f3', {'n': 0})], 'd3q27'),
    'lbm_d3q27_carleman_quarter': ({}, [('S', {'n': 1}), ('f1', {'n': 1}), ('f2', {'n': 0}), ('f3', {'n': 0})],
                                   'd3q27_quarter'),
}
RUNS = {**CARLEMAN, **RUNS}

# the per-site blocks on every site of a lattice of 2^n sites (the 2^100 runs use these): I (x) block
for _base in ['lbm_d3q27_quadratic', 'lbm_d3q27_quadratic_tiled', 'lbm_bgk_collision_d2q9', 'lbm_bgk_collision_d3q15',
              'lbm_bgk_collision_d3q19', 'lbm_bgk_collision_d3q27', 'lbm_carleman_second_order_d2q9',
              'lbm_quadratic_collision_d2q9', 'lbm_advection_diffusion_equilibrium_d2q5']:
    _c, _s, _o = RUNS[_base]
    RUNS[_base + '_lattice'] = (_c, [{'n': 1}], lambda p, c, _o=_o: np.kron(np.eye(2 ** p['n']), _o({}, c)))

def main():
    fe = Path(sys.argv[1]).resolve()
    if len(sys.argv) > 2 and sys.argv[2] == '--lo':
        sys.path.insert(0, str(fe))
        import check_lo
        return check_lo.check_lo(sys.argv[3:])
    names = sys.argv[2:] or list(CARLEMAN_TYPED) + list(RUNS) + list(REFUSED)
    sys.path.insert(0, str(fe))
    import marble_quantum as marble
    import importlib
    for mod in ('marble_quantum.limits',
                'marble_quantum.semantics.denotation_matrix'):   # where the front end keeps the guard
        try:
            importlib.import_module(mod)
        except ImportError:
            pass
    # The front end's eval guard, raised for this check only. A module that did `from ... import MAX_DIM` holds its
    # own copy, so every loaded marble_quantum module that has one is raised.
    raised = []
    for name, mod in list(sys.modules.items()):
        if ((name == 'marble_quantum' or name.startswith('marble_quantum.'))
                and isinstance(getattr(mod, 'MAX_DIM', None), int)):
            mod.MAX_DIM = max(mod.MAX_DIM, 2 ** 16); raised.append(name)
    if not raised:
        print('note: no MAX_DIM guard found in the front end; large programs may hit its default')
    d1_matrix = (sys.modules.get('marble_quantum.semantics.d1_matrix')
                 or sys.modules.get('marble_quantum.semantics.exact'))
    bad = 0
    for name in names:
        try:
            bad += check_one(marble, d1_matrix, fe, name)
        except marble.MarbleError as e:        # an accepted program the front end rejects: a failure, then go on
            print(f'{name}: REJECTED by the front end: {str(e).splitlines()[0][:300]}'); bad += 1
    print('failures:', bad)
    return bad

def check_one(marble, d1_matrix, fe, name):
    bad = 0
    path = HERE / 'programs' / f'{name}.mb'
    if name in REFUSED:
        try:
            marble.check_file(path, lib_dirs=[fe / 'lib'])
            print(f'{name}: accepted, expected error[{REFUSED[name]}]'); bad += 1
        except marble.MarbleError as e:
            ok = REFUSED[name] in str(e)
            print(f"{name}: refused, {'as expected' if ok else 'WRONG: ' + str(e)[:200]}"); bad += not ok
        return bad
    if name in CARLEMAN_TYPED:
        consts, defs, lat = CARLEMAN_TYPED[name]
        text = path.read_text()                    # the definitions first: they do not need the axes rule
        cut = text.index('# the result')
        for d, p in defs:
            t0 = time.time()
            sub = HERE / 'programs' / f'.{name}.{d}.mb'
            sub.write_text(text[:cut] + d + '\n')
            try:
                M = np.asarray(marble.evaluate_with_doubles(marble.check_file(sub, lib_dirs=[fe / 'lib']), p,
                                                            consts).matrix, dtype=complex)
            finally:
                sub.unlink()
            R = np.asarray(_blocks(lat, d)(p, consts), dtype=complex)
            same = M.shape == R.shape and np.allclose(M, R, atol=1e-12, rtol=0)
            print(f"{name}.{d} {p}: {M.shape[0]} x {M.shape[1]}, {'matches' if same else 'DIFFERS'} the reference "
                  f"({time.time() - t0:.1f} s)")
            if not same:
                bad += 1
                if M.shape == R.shape:
                    print('   max |difference|', np.abs(M - R).max())
        marble.check_file(path, lib_dirs=[fe / 'lib'])
        print(f'{name}: type-checks (the whole matrix is checked through lbm_d1q3_carleman, same assembly)')
        return bad
    consts, sizes, oracle = RUNS[name]
    prog = marble.check_file(path, lib_dirs=[fe / 'lib'])
    for p in sizes:
        t0 = time.time()
        M = np.asarray(marble.evaluate_with_doubles(prog, p, consts).matrix, dtype=complex)
        R = np.asarray(oracle(p, consts), dtype=complex)
        same = M.shape == R.shape and np.allclose(M, R, atol=1e-12, rtol=0)
        s1 = np.linalg.norm(M, 2) if max(M.shape) <= 4096 else float('nan')
        print(f"{name} {p}: {M.shape[0]} x {M.shape[1]}, {'matches' if same else 'DIFFERS'} the reference; "
              f"sigma1 {s1:.10g} ({time.time() - t0:.1f} s)")
        if not same:
            bad += 1
            if M.shape == R.shape:
                print('   max |difference|', np.abs(M - R).max())
    return bad

if __name__ == '__main__':
    sys.exit(1 if main() else 0)
