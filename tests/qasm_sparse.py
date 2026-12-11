"""The sparse reader of tests/qasm_sim.py: the same statements, read by the same rules, on sparse states, every column
at once. A live amplitude is an entry of three arrays: its basis index (in 64-bit words, as a circuit may have more
qubits), its column and its value; no two entries share a basis index and a column. A circuit of many qubits is read
where few amplitudes are live (a block encoding's ancillas, mostly |0>), each statement a few array operations over
every column: a diagonal or a flip in place, any other one-qubit gate by merging the pairs it makes. block(text,
outcome) is qasm_sim.block(text, outcome) for any width."""
import re

import numpy as np

from qasm_sim import Program, QasmError, angle, gate_matrix

WORD = 64
ONE = np.uint64(1)
BUDGET = 1 << 22  # the live entries one read holds at once: a file's columns are read in chunks within it


def operations(program):
    """The body as operations: ('measure', p), ('if',), ('end',), ('gphase', mask, value, phase),
    ('swap', mask, value, a, b) and ('u', mask, value, t, (u00, u01, u10, u11)), the controls as a mask and the values
    they need."""
    out = []
    for line in program.body:
        if line == '}':
            out.append(('end',))
            continue
        if (m := re.fullmatch(r'm = measure (\S+);', line)):
            out.append(('measure', program.qubits[m[1]]))
            continue
        if re.fullmatch(r'if \(m\) \{', line):
            out.append(('if',))
            continue
        m = re.fullmatch(r'((?:(?:ctrl|negctrl)(?:\(\d+\))? @ )*)(\w+)(?:\((.*)\))? ?(.*);', line)
        if m is None:
            raise QasmError(f'a statement outside the subset: {line}')
        modifiers, name, args, operands = m[1], m[2], m[3], [o for o in m[4].split(', ') if o]
        positions = [program.qubits[o] for o in operands]
        controls = []
        for kind, count in re.findall(r'(ctrl|negctrl)(?:\((\d+)\))? @ ', modifiers):
            controls += [(kind == 'ctrl')] * int(count or 1)
        if name == 'cz':
            controls, name = [True], 'z'
        mask = value = 0
        for want, p in zip(controls, positions):
            mask |= 1 << p
            value |= (1 << p) if want else 0
        targets = positions[len(controls):]
        if name == 'gphase':
            out.append(('gphase', mask, value, complex(np.exp(1j * angle(args)))))
        elif name == 'swap':
            out.append(('swap', mask, value, *targets))
        else:
            (t,) = targets
            u = gate_matrix(name, args)
            out.append(('u', mask, value, t, tuple(complex(u[i, j]) for i in (0, 1) for j in (0, 1))))
    return out


def words_of(x, count):
    """A basis index (a mask) as `count` 64-bit words, lowest first."""
    return np.array([(x >> (WORD * w)) & ((1 << WORD) - 1) for w in range(count)], dtype=np.uint64)


def held(words, mask, value):
    """The entries whose qubits under `mask` hold `value` (both in words)."""
    hit = np.ones(words.shape[1], dtype=bool)
    for w in np.nonzero(mask)[0]:
        hit &= (words[w] & mask[w]) == value[w]
    return hit


def bit(words, p):
    return ((words[p // WORD] >> np.uint64(p % WORD)) & ONE).astype(bool)


def flip(words, chosen, p):
    words[p // WORD, chosen] ^= ONE << np.uint64(p % WORD)


def merged(words, column, a0, a1, t):
    """The entries a one-qubit gate on t makes, (words with t cleared, a0) and (words with t set, a1), an entry and its
    partner on t merged: each pair's amplitudes summed, the zeros dropped."""
    words = words.copy()
    words[t // WORD] &= ~(ONE << np.uint64(t % WORD))
    order = np.lexsort((*words, column))
    words, column, a0, a1 = words[:, order], column[order], a0[order], a1[order]
    first = np.ones(len(column), dtype=bool)
    first[1:] = column[1:] != column[:-1]
    for w in words:
        first[1:] |= w[1:] != w[:-1]
    starts = np.nonzero(first)[0]
    words, column = words[:, starts], column[starts]
    a0, a1 = np.add.reduceat(a0, starts), np.add.reduceat(a1, starts)
    set_ = words.copy()
    flip(set_, slice(None), t)
    words, column, amp = np.concatenate([words, set_], 1), np.concatenate([column, column]), np.concatenate([a0, a1])
    live = amp != 0
    return words[:, live], column[live], amp[live]


def run(program, ops, count: int, codes: int, column, outcome):
    """The state after the body, every column in `column` (an array of data-register codes) at once, each starting as
    its code on the data register and 0 elsewhere: (words, column, amp), and the most entries live at any statement."""
    data = [program.qubits[f'data[{k}]'] for k in range(sum(q.startswith('data[') for q in program.qubits))]
    words = np.zeros((count, len(column)), dtype=np.uint64)
    for k, p in enumerate(data):
        words[p // WORD] |= ((column >> k) & 1).astype(np.uint64) << np.uint64(p % WORD)
    amp = np.ones(len(column), dtype=complex)
    peak = len(amp)
    measured, taken, skipping = None, 0, False
    for op in ops:
        kind = op[0]
        if kind == 'end':
            skipping = False
            continue
        if skipping:
            continue
        if kind == 'measure':
            taking = outcome if isinstance(outcome, int) else outcome[taken % len(outcome)]
            taken += 1
            kept = bit(words, op[1]) == bool(taking)
            weight = np.abs(amp) ** 2
            total = np.bincount(column, weight, codes)
            probability = np.bincount(column[kept], weight[kept], codes) / np.maximum(total, 1e-300)
            off = (total > 0) & (np.abs(probability - 0.5) > 1e-9)
            if off.any():
                raise QasmError(f'the AND uncompute measures with probability {probability[off][0]}, not 1/2')
            words, column, amp = words[:, kept], column[kept], amp[kept] * np.sqrt(2)
            measured = taking
            continue
        if kind == 'if':
            skipping = not measured
            continue
        hit = held(words, words_of(op[1], count), words_of(op[2], count))
        if kind == 'gphase':
            amp[hit] *= op[3]
        elif kind == 'swap':
            a, b = op[3], op[4]
            chosen = hit & (bit(words, a) != bit(words, b))
            flip(words, chosen, a)
            flip(words, chosen, b)
        else:
            t, (u00, u01, u10, u11) = op[3], op[4]
            one = bit(words, t)
            if u01 == 0 and u10 == 0:  # diagonal
                amp[hit & ~one] *= u00
                amp[hit & one] *= u11
            elif u00 == 0 and u11 == 0:  # a flip, with phases
                amp[hit] *= np.where(one[hit], u01, u10)
                flip(words, hit, t)
            else:
                ones = one[hit]
                a = amp[hit]
                made = merged(words[:, hit], column[hit], np.where(ones, u01, u00) * a, np.where(ones, u11, u10) * a, t)
                rest = ~hit
                words = np.concatenate([words[:, rest], made[0]], 1)
                column = np.concatenate([column[rest], made[1]])
                amp = np.concatenate([amp[rest], made[2]])
                peak = max(peak, len(amp))
    return words, column, amp, peak


def columns_of(text, outcome, columns):
    """The block's columns at the codes `columns`, in increasing order (an array of the output's rows by them): read in
    chunks whose live entries keep within BUDGET, each chunk's size set by the last one's entries per column."""
    program = Program(text)
    ops = operations(program)
    count = -(-len(program.qubits) // WORD)
    codes = 1 << sum(q.startswith('data[') for q in program.qubits)
    outputs = [program.qubits[q] for q in program.output]
    rest = 0
    for q, p in program.qubits.items():
        if q not in program.output:
            rest |= 1 << p
    wanted = np.unique(np.asarray(columns, dtype=np.int64))
    out = np.zeros((1 << len(outputs), len(wanted)), dtype=complex)
    k, size = 0, 1
    while k < len(wanted):
        chunk = wanted[k:k + size]
        words, column, amp, peak = run(program, ops, count, codes, chunk, outcome)
        kept = held(words, words_of(rest, count), words_of(0, count))
        row = np.zeros(int(kept.sum()), dtype=np.int64)
        for j, p in enumerate(outputs):
            row |= bit(words[:, kept], p).astype(np.int64) << j
        np.add.at(out, (row, k + np.searchsorted(chunk, column[kept])), amp[kept])
        k += len(chunk)
        size = max(1, BUDGET * len(chunk) // max(peak, 1))
    return out


def work(text, sample, columns: int) -> float:
    """An estimate of reading `columns` columns of the file: the most entries live per column while the columns at the
    codes `sample` are read, times the columns, times the statements."""
    program = Program(text)
    chunk = np.unique(np.asarray(sample, dtype=np.int64))
    _, _, _, peak = run(program, operations(program), -(-len(program.qubits) // WORD),
                        1 << sum(q.startswith('data[') for q in program.qubits), chunk, 0)
    return peak / len(chunk) * columns * len(program.body)


def block(text, outcome=0, columns=None):
    """qasm_sim.block(text, outcome), read on sparse states: only the columns at the codes `columns` where it is
    given, the others left 0."""
    codes = 1 << sum(q.startswith('data[') for q in Program(text).qubits)
    wanted = np.arange(codes) if columns is None else np.unique(np.asarray(columns, dtype=np.int64))
    read = columns_of(text, outcome, wanted)
    out = np.zeros((read.shape[0], codes), dtype=complex)
    out[:, wanted] = read
    return out


def part(text, outcome, columns):
    """block(text, outcome, columns)'s columns alone, in increasing order."""
    return columns_of(text, outcome, columns)


def block_parallel(text, outcome=0, pool=None, parts=1, columns=None):
    """block(text, outcome, columns), the columns (all where `columns` is None) read in `parts` interleaved shares by
    `pool` (a concurrent.futures executor whose workers can import this module), or in one where there is no pool."""
    codes = 1 << sum(q.startswith('data[') for q in Program(text).qubits)
    wanted = list(range(codes)) if columns is None else sorted(set(columns))
    if pool is None or parts <= 1 or len(wanted) < 2 * parts:
        return block(text, outcome, None if columns is None else wanted)
    shares = [wanted[k::parts] for k in range(parts)]
    out = None
    for share, read in zip(shares, pool.map(part, [text] * parts, [outcome] * parts, shares)):
        if out is None:
            out = np.zeros((read.shape[0], codes), dtype=complex)
        out[:, share] = read
    return out
