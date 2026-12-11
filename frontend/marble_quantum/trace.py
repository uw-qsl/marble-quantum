"""What the compiler did to a program, in plain words, for the compile trace (marble_quantum/trace_stages.py): the
rewrite rules normalization applied and how often, the alternatives exploration added to the search, and how each
headline circuit is built, read off a compile report. Every named step comes with one jargon-free sentence and a tiny
example. The glossary names every reduction rule, exploration rule, construction, combinator and cost model the compiler
can report (tests/test_trace.py checks it against the sources)."""
from __future__ import annotations

from marble_quantum.diagnostics import shorten_long_numbers

# Each entry: (what it does, a tiny example).
RULES = {
    'constant extraction': ('A constant factor of every entry is taken out in front of the matrix.',
                            '[[3, 3], [0, 3]] becomes 3 · [[1, 1], [0, 1]].'),
    'scale extraction': ('Factors of an entry that read only the row (or only the column) are taken out as a '
                          'diagonal matrix.',
                          'entries (i + 1)·[j = i + 1] become diag(1, 2, 3, …) times the shift [j = i + 1].'),
    'entry sum': ('A matrix whose entries are sums becomes a sum of matrices, grouping the terms by what they read.',
                  'entries a·[i = j] + b·[j = i + 1] become a·I + b·S, S the shift.'),
    'diagonal factors': ('A diagonal whose weight is a product is also tried as the product of its factors\' diagonals.',
                         'diag(f·g) is also tried as diag(f) @ diag(g).'),
    'distribution': ('Inside an entry, a product with a sum is multiplied out.', '2·(x + y) becomes 2·x + 2·y.'),
    'exponential split': ('An exponential (a power, or a phase) of a sum whose parts read different indices becomes a '
                          'product.',
                          'e^(i + j) becomes e^i · e^j, one factor per index.'),
    'identity removal': ('Multiplying by the identity matrix is dropped.', 'I · M becomes M.'),
    'image extraction': ('A matrix that reads its row through a one-to-one formula is also tried as that map times a matrix '
                         'of the formula\'s value.', 'entries 1 + [i = (j + 1) mod N] are also tried as (J + I) · S.'),
    'index-map extraction': ('A matrix that reads its row through a formula (such as i div 2) becomes a map sending '
                             'each row to that formula\'s value, times a smaller matrix.',
                             'the rows (a, b), (a, b), (c, d), (c, d) are rows 0, 1 → 0 and 2, 3 → 1, times '
                             '[[a, b], [c, d]].'),
    'inner-sum product': ('An entry that is a sum over k of (row part)·(column part) becomes a matrix product.',
                          'entries Σ_k a(i, k)·b(k, j) become the product A · B.'),
    'interchange': ('A product of two tensor products is regrouped factor by factor.',
                    '(A ⊗ B) · (C ⊗ D) becomes (A · C) ⊗ (B · D).'),
    'matrix distribution': ('A sum of matrices inside a product, a tensor product or an indexed sum is multiplied '
                            'out.', '(A + B) · C becomes A · C + B · C.'),
    'side cut': ('A phase or sign whose exponent multiplies a row part by a column part is also tried split by sides.',
                 'phase((N − 1 − i)·j, N) is also tried as phase((N − 1)·j, N)·phase(−i·j, N), a diagonal and the '
                 'Fourier transform.'),
    'bitwise brackets': ('A comparison of a bitwise form of the row and the column with 0 is also tried bit by bit.',
                         '[(i & j) = 0] is also tried as the product over the bits k of [i_k·j_k = 0].'),
    'pinned-sum collapse': ('A sum over x in which x is forced to one value keeps only that term.',
                            'Σ_x [x = 2]·f(x) becomes f(2).'),
    'scale floating': ('Constant multiples move outward through products and sums so that they meet in one place.',
                       '(2·A) · (3·B) becomes 6·(A · B).'),
    'selector pushing': ('A block-diagonal stack of products becomes a product of block-diagonal stacks.',
                         'diag(A₁B₁, A₂B₂) becomes diag(A₁, A₂) · diag(B₁, B₂).'),
    'sum lifting': ('A sum inside an entry is lifted out as a sum of matrices.',
                    'entries Σ_k f_k(i, j) become Σ_k of the matrices F_k.'),
    'sum narrowing': ('A sum over an index moves onto the only factor that reads it; a sum over an unread index '
                      'becomes a multiple.', 'Σ_k (A_k ⊗ B) becomes (Σ_k A_k) ⊗ B; Σ_{k<3} A becomes 3·A.'),
    'sum sinking': ('A sum of matrices moves into the entries, onto the factors that read its index.',
                    'Σ_k of the matrices g_k(i)·h(i, j) becomes the matrix (Σ_k g_k(i))·h(i, j).'),
    'scale split': ('A weight that is a sum is also tried as the sum of the matrices of its summands.',
                     'diag(a + b) is also tried as diag(a) + diag(b).'),
    'Kronecker split': ('A matrix whose entries factor into pieces over separate indices becomes a tensor product of '
                        'smaller matrices.', 'entries [i₁ = j₁]·a(i₂, j₂) become I ⊗ A.'),
}

EXPLORATION_RULES = {
    'bracket complement': ('An entry with one bracket factor [c] other than an equality is also tried as the rest minus [not c] times the rest.',
                           '[i != j] is also tried as 1 - [i == j], the all-ones matrix minus the identity.'),
    'bracket signs': ('A comparison of two values that are each 0 or 1 is also tried written with signs.',
                      '[parity(i) = parity(j)] is also tried as (1 + (−1)^parity(i)·(−1)^parity(j))/2.'),
    'windows': ('A periodic stencil is also tried as a sum of small local blocks placed along the grid.',
                'the ring Laplacian is also tried as overlapping 2 × 2 blocks [[1, −1], [−1, 1]].'),
    'early split': ('A matrix whose entry is a sum is also tried summand by summand, each summand split into independent '
                    'pieces.', '[i₁ = 0]·a(i₂, j₂) + [i₁ = 1]·b(i₂, j₂) is also tried as a block matrix of A and B.'),
    **{rule: RULES[rule] for rule in ('side cut', 'bitwise brackets', 'scale extraction', 'diagonal factors',
                                    'scale split', 'Kronecker split', 'image extraction')},
    'order split': ('A double sum over one set is also tried as its diagonal plus the pairs k < l.',
                    'Σ_k Σ_l x_k x_l is also tried as Σ_k x_k² + Σ_{k<l} 2·x_k x_l.'),
    'offsets': ('A matrix whose entries depend only on i − j is also tried as a sum of shifts, one per offset.',
                '[[a, b], [c, a]] is also tried as a·I + b·S + c·S⁻¹, S the shift.'),
    'merging': ('Summands with a common factor are also tried with that factor taken out.',
                'L·R₁ + L·R₂ is also tried as L·(R₁ + R₂).'),
    'common scale': ('Summands that are scaled by one number are also tried with the number taken out.',
                     '3·A + 3·B is also tried as 3·(A + B).'),
    'like terms': ('Summands that are multiples of one matrix are also tried added up.', 'X + 2·X is also tried as 3·X.'),
    'family weights': ('A sum over a family whose body has factors that read the family\'s index alone is also tried with '
                       'them taken out as weights.', 'Σ_d ⟦c[d]·[i = (j + d) mod N]⟧ is also tried as Σ_d c[d]·S^d.'),
    'phase extraction': ('An exponential whose exponent has a part that is π·i times a number is also tried as a phase '
                         'times the exponential of the rest: e^(π·i·t + z) as phase(t, 2)·e^z.',
                         'diag(e^((2πi − 1)·k/4)) is also tried as diag(i^k)·diag(e^(−k/4)), a phase times a real '
                         'diagonal.'),
}

CONSTRUCTIONS = {
    'map': ('A permutation of basis states (x goes to f(x)), built from additions and bit flips.',
            'the cyclic shift on 4 points: 0→1, 1→2, 2→3, 3→0.'),
    'map with fibres': ('A map that also forgets part of the index (several x land on one row).',
                        'x ↦ x div 2 on 4 points: 0, 1 → 0 and 2, 3 → 1.'),
    'diagonal': ('A diagonal matrix, its entries written as phases or rotations.', 'diag(1, −1) is a Z gate.'),
    'per-value loader': ('A diagonal (or small table) whose values are loaded one stored value at a time.',
                         'diag(0.1, 0.4, 0.2, 0.3) from a table of four numbers.'),
    'entry loader': ('A general matrix loaded entry by entry from its values (the fallback when nothing finer '
                     'applies).', 'any 2 × 2 matrix [[a, b], [c, d]] from its four entries.'),
    'dense': ('A small fixed matrix built exactly as a circuit, at its largest singular value.',
              '[[1, 1], [1, −1]]/√2 is a Hadamard gate.'),
    'compression': ('A fixed matrix reduced to its essential part by a change of basis, built at its largest singular '
                    'value.', '[[1, 1], [1, 1]] is 2 times the projector onto (1, 1)/√2.'),
    'rank one': ('A matrix u·vᵀ, built from a state for u and a state for v.', '[[1, 1], [1, 1]] is (1, 1)·(1, 1)ᵀ.'),
    'fused sum': ('A sum of tensor products sharing structure, built together instead of term by term.',
                  'X ⊗ X + Y ⊗ Y as one block instead of two.'),
    'gather': ('The assembly map of a mesh: each element sends its corners to their nodes.',
               'a 1D mesh of 2 elements on 3 nodes: element 0 has nodes 0, 1; element 1 has nodes 1, 2.'),
    'tight gather': ('The assembly map built so that each node is reached exactly by the elements that touch it '
                     '(fewer at the boundary).', 'on a 1D mesh the end nodes have one element, the middle ones two.'),
    'classes': ('A finite-element matrix assembled with one corrected element block per kind of element (corner, '
                'edge, interior).', 'a beam with a fixed left end: the end element gets its own block.'),
    'phases': ('An element matrix whose blocks differ by region, built as one choice over the regions.',
               'a plate with a stiffer inclusion: two blocks, chosen by where the element is.'),
    'product over bits': ('A matrix whose entry is a product of one factor per bit, a 2 × 2 matrix on each bit (its '
                          'tensor product), built bit by bit.',
                          'the Hadamard on 2 bits, H ⊗ H: [[1, 1], [1, −1]]/√2 on each bit.'),
    'characters': ('A diagonal of a periodic function of the index, built from a few Fourier modes.',
                   'diag(cos(2πk/4)) for k = 0, 1, 2, 3.'),
    'Walsh–Hadamard': ('A diagonal written as a sum of products of ±1 bit values, built from its Walsh terms.',
                       'diag(1, 1, 1, −1) = (1 + Z₁ + Z₂ − Z₁Z₂)/2.'),
    'fourier': ('The quantum Fourier transform on the index register.',
                'on 2 points it is the Hadamard gate [[1, 1], [1, −1]]/√2.'),
    'anchored': ('A sum of the same small operator placed at many sites (a lattice term), built by choosing the site.',
                 'Σ_p Z_p on a ring of n spins: one Z at each site.'),
    'stars': ('A lattice sum regrouped into anticommuting sets, each built at the length of its coefficient vector.',
              'X + Z is one set: (X + Z)/√2 is a reflection, so α is √2, not 2.'),
    'exclusive shifts': ('Shifts that act on different residues (say odd and even sites) combined into one '
                         'permutation.', 'odd sites move right and even sites move left: one swap of neighbours.'),
    'symbol': ('A periodic stencil built through the Fourier transform: transform, apply the stencil\'s values on the '
               'frequencies, transform back.', 'on a ring, I + S + S⁻¹ has the values 1 + 2·cos(2πk/N).'),
    'diagonalization': ('A matrix that a cheap change of basis makes diagonal, built as the change of basis, the '
                        'diagonal and the change back, at its largest singular value.',
                        'one particle hopping on a ring of 4 sites has energies 2, 0, −2, 0: the many-particle term is '
                        'built from those.'),
}

COMBINATORS = {
    '+': ('A sum of two parts, built as a weighted choice between them; α adds.', 'X + Z: α = 1 + 1 = 2.'),
    '⊗': ('A tensor product: the parts act on separate registers at once; α multiplies.',
          'X ⊗ Z acts with X on the first qubit and Z on the second.'),
    '@': ('A matrix product: one part after the other; α multiplies.', 'X @ Z applies Z first, then X.'),
    '·': ('A constant multiple: the same circuit, α multiplied by the constant\'s size.', '3·X is X with α = 3.'),
    'Σ': ('A sum over an index: a choice of the index values, all at once; α adds over them.',
          'Σ_k Z_k on 3 qubits: α = 3.'),
    '⊕': ('A block-diagonal stack: the index register chooses the block.',
          'diag(A, B): A on the first half, B on the second.'),
    'blocks': ('A block matrix whose blocks are weighted so that α follows the norm of the small matrix of the '
               'blocks\' sizes, not their sum.',
               '[[A, B], [0, A]] with A, B of norm 1: α about 1.6 (the norm of [[1, 1], [0, 1]]), not 3.'),
    'coupled': ('A sum D + E where E only touches a small part of the space: the small part gets its own exact '
                'block, the rest keeps D.',
                'D = 3 everywhere and E adds 1 from state 1 to state 0: those 2 states form a 2 × 2 block of norm '
                '3.54.'),
}

# The cost models the second headline can rank by (marble compile --cost), by their name
# with ε for the accuracy.
COST_MODELS = {
    't+r': ('The default: the expensive gates counted one each, a T gate and an arbitrary rotation alike.',
            '4 T gates and 2 rotations cost 4 + 2 = 6.'),
    't@ε': ('Each arbitrary rotation counted as the T gates its approximation to accuracy ε takes, about 3·log₂(1/ε) '
            'of them, beside the T gates.', 'at ε = 1e-10 a rotation takes 100 T: 4 T and 2 rotations cost 204.'),
    'clifford+t@ε': ('Every gate counted once after each rotation is approximated to accuracy ε: the T gates, the '
                     'cheaper Clifford gates, and the rotations\' own.',
                     'at ε = 1e-10, 4 T, 10 Cliffords and 2 rotations (201 gates each) cost 416.'),
}


def cost_model_kind(name: str) -> str:
    """A model's glossary entry: its name with ε for its accuracy (t@1e-10 is t@ε)."""
    return name.split('@')[0] + ('@ε' if '@' in name else '')


# α, T, R and qubits in plain words, printed once.
ERROR_DIGITS = 3
MEASURES = ('α times the ideal circuit block equals M (smaller α takes fewer repetitions to use it); T and '
            'R count the expensive gates (T gates and arbitrary rotations); qubits is the circuit\'s width. '
            f'Bounds for the angles as printed are rounded up to {ERROR_DIGITS} significant digits.')


def _line(name: str, entry: tuple[str, str] | None, count: str = '') -> str:
    what, example = entry or ('(not in the glossary)', '-')
    return f'- {name}{count}: {what} Example: {example}'


def value_at(cost: dict, k: int) -> str:
    """A cost's value at the k-th target size: its decimal, else its exact value (a long number in it shortened, as a
    message writes it), else '?'."""
    values = cost.get('decimal') or cost.get('at') or []
    return shorten_long_numbers(values[k]) if k < len(values) else '?'


def rule_lines(trace: dict) -> list[str]:
    """Each rule normalization applied, the most applied first, and how often."""
    rules = trace.get('rules') or {}
    return [_line(name, RULES.get(name), f' ×{count}')
            for name, count in sorted(rules.items(), key=lambda kv: (-kv[1], kv[0]))] or \
        ['- none: the program was already in reduced form.']


def exploration_rule_lines(trace: dict) -> list[str]:
    """Each exploration rule that added nodes, in the order the rules ran, and its node count."""
    return [_line(name, EXPLORATION_RULES.get(name), f' (+{added})') for name, added in (trace.get('explorationRules') or {}).items()
            if added] or ['- none.']


def headline_name(report: dict, mark: str) -> str:
    """A headline's mark in words: "both" is the least α and the least cost at once."""
    cost = (report.get('costModel') or {}).get('headline') or 'least α·(T + R)'
    return f'least α and {cost}' if mark == 'both' else mark


def chosen_lines(report: dict) -> list[str]:
    """The cost model where it is not the default, and each headline's circuit with the constructions and combinators
    it uses."""
    out = []
    model = report.get('costModel')
    if model:
        out.append(_line(f'the cost model {model["name"]} (cost {model["measure"]})',
                         COST_MODELS.get(cost_model_kind(model['name']))))
    headlines = [r for r in report.get('frontier') or [] if r.get('headline')]
    for r in headlines:
        out.append(f'- {headline_name(report, r["headline"])}: {r["realization"]}')
        out += ['  ' + _line(name, CONSTRUCTIONS.get(name) or COMBINATORS.get(name)) for name in r.get('parts') or []]
    if not headlines:
        out.append('- none: no circuit was found (see the report\'s refusals).')
    return out
