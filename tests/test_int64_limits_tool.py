"""tools/int64_limits.py without compiling (tools/check.sh runs the programs under the sanitizers): a sanitizer's report
read as the function of ours where it happened and the operation's kind, past a library header as the function of
ours that called it, with or without the frames' files, and a report that names no function of ours never accepted;
a compile, a refusal (by its first clause), an internal error, an exit without a diagnostic, a hang, a memory error and
an abort told apart; and tests/ledger/int64_limits.tsv naming existing programs, outcomes the tool can give and, for
each outcome that shows a fault, a known fault."""
from pathlib import Path

import expected_failures as E
import int64_limits as L

ROOT = Path(__file__).resolve().parent.parent

# Reports as the sanitizer build prints them, the frames' parameter lists shortened.
NEGATION = """../../compiler/lib/Certify/CertifierBoxes.cpp:39:79: runtime error: negation of -9223372036854775808 \
cannot be represented in type 'long long'
    #0 0x00010050ed80 in marble::certify::Certifier::toeplitz(marble::saturate::ClassId) CertifierBoxes.cpp:39
    #1 0x00010059106c in marble::certify::Certifier::witnessesIn(marble::saturate::ClassId) CertifierWitnesses.cpp:132
SUMMARY: UndefinedBehaviorSanitizer: undefined-behavior ../../compiler/lib/Certify/CertifierBoxes.cpp:39:79
"""
IN_HEADER = """/toolchain/include/c++/v1/__math/abs.h:63:26: runtime error: negation of -9223372036854775808 \
cannot be represented
    #0 0x0001022f4c1c in long long std::__1::__math::abs[abi:sqn230102]<int>(long long) abs.h:63
    #1 0x0001022f4c1c in marble::certify::Certifier::collectBoxes(marble::saturate::ClassId) CertifierBoxes.cpp:125
    #2 0x0001022f50a0 in marble::certify::Certifier::boxesOf(marble::saturate::ClassId) CertifierBoxes.cpp:147
"""
ANONYMOUS = """../../compiler/lib/Construct/AnchoredStarsRead.cpp:154:69: runtime error: signed integer overflow: \
-2 - 9223372036854775807 cannot be represented in type 'long long'
    #0 0x00010097ae14 in marble::construct::(anonymous namespace)::Reader::read(int const&) AnchoredStarsRead.cpp:154
"""
SECOND_IN_FILE = """../../compiler/lib/Certify/CertifierBoxes.cpp:52:10: runtime error: signed integer overflow: \
9223372036854775807 + 1 cannot be represented in type 'long long'
    #0 0x00010050ed80 in marble::certify::Certifier::toeplitz(marble::saturate::ClassId) CertifierBoxes.cpp:52
"""


def test_a_report_is_read_as_the_function_of_ours_and_the_operations_kind():
    assert L.outcome(134, NEGATION) == ('undefined certify::Certifier::toeplitz negation',
                                        "CertifierBoxes.cpp:39: negation of -9223372036854775808 cannot be represented "
                                        "in type 'long long'")
    assert L.outcome(134, IN_HEADER)[0] == 'undefined certify::Certifier::collectBoxes negation'
    assert L.outcome(134, ANONYMOUS)[0] == 'undefined construct::Reader::read signed integer overflow'
    # another undefined operation in the same file and function is another outcome, not the row's
    assert L.outcome(134, SECOND_IN_FILE)[0] == 'undefined certify::Certifier::toeplitz signed integer overflow'


def test_a_frame_without_its_file_still_names_its_function_and_one_of_no_function_of_ours_is_unsymbolized():
    """A symbolizer that finds no line table prints the binary and an offset instead of the file; one that finds no
    symbols at all names no function of ours, which no row may expect."""
    report = (NEGATION.splitlines()[0] + '\n    #0 0x0001 in marble::certify::Certifier::toeplitz(marble::saturate::'
              'ClassId) (/build/asan/compiler/marblec:arm64+0x100172d80)\n')
    assert L.outcome(134, report)[0] == 'undefined certify::Certifier::toeplitz negation'
    header = (IN_HEADER.splitlines()[0] + IN_HEADER.splitlines()[1] + '\n    #0 0x0001 in long long std::__1::__math::'
              'abs<int>(long long) (/m:arm64+0x1)\n    #1 0x0001 in marble::certify::Certifier::collectBoxes(int) '
              '(/m:arm64+0x2)\n')
    assert L.outcome(134, header)[0] == 'undefined certify::Certifier::collectBoxes negation'
    bare = NEGATION.splitlines()[0] + '\n    #0 0x0001 in <unknown module>\n'
    assert L.outcome(134, bare)[0] == f'undefined {L.UNSYMBOLIZED} negation'


def test_a_compile_a_refusal_an_internal_error_and_a_silent_exit_are_told_apart():
    assert L.outcome(0, '') == (L.COMPILED, 'compiled')
    assert L.outcome(1, '<program>:1:1: error: cannot size a register: 2^64 qubits\n^\n')[0] == \
        'refused: cannot size a register'
    assert L.outcome(1, '<program>:1:1: error: internal error: a lower bound on σ₁ above α at n = 2: 5\n')[0] == \
        'internal error: a lower bound on σ₁ above α at n = 2'
    # as the compiler's one renderer words a fault: an internal error, never a refusal
    rendered = ('<program>:1:1: error: error.internal: MARBLE found a compiler fault during checking the σ₁ '
                'certificate. broken invariant `a lower bound on σ₁ above α at n = 2: 5`\nYour program is not at fault.\n')
    assert L.outcome(1, rendered)[0].startswith(f'{L.INTERNAL}: ')
    assert L.outcome(1, '')[0] == 'no diagnostic'


def test_a_hang_a_memory_error_and_an_abort_are_told_apart():
    assert L.outcome(142, '')[0] == L.HANGS
    assert L.outcome(1, '==1==ERROR: AddressSanitizer: heap-use-after-free\nSUMMARY: AddressSanitizer: x\n') == (
        'memory error', 'SUMMARY: AddressSanitizer: x')
    assert L.outcome(134, 'Assertion failed: (x), function f')[0] == 'aborted'


def test_a_function_name_drops_marble_its_parameters_and_an_anonymous_namespace():
    assert L.function_name('marble::certify::Certifier::toeplitz(marble::saturate::ClassId)') == \
        'certify::Certifier::toeplitz'
    assert L.function_name('marble::construct::(anonymous namespace)::Reader::read(int)') == 'construct::Reader::read'
    assert L.kind_of('shift exponent 64 is too large for 64-bit type') == 'shift exponent'


def test_each_row_names_a_program_an_outcome_and_where_it_shows_a_fault_a_known_fault():
    faults = {row['fault'] for row in E.read_rows(E.LEDGERS / 'faults.tsv')}
    rows = E.read_rows(L.LEDGER)
    assert len({(row['program'], row['sizes']) for row in rows}) == len(rows)
    for row in rows:
        assert (ROOT / row['program']).is_file() and row['sizes'], row
        assert (row['sizes'] == '-') == row['program'].endswith('.mlir'), row
        outcome = row['outcome']
        assert outcome in (L.COMPILED, L.HANGS) or outcome.startswith((f'{L.REFUSED}: ', f'{L.INTERNAL}: ')) or \
            outcome.startswith(f'{L.UNDEFINED} ') and len(outcome.split()) >= 3 and L.UNSYMBOLIZED not in outcome, row
        shows = outcome.startswith((L.UNDEFINED, L.HANGS, L.INTERNAL))
        assert (row['fault'] != '-') == shows, row
        assert row['fault'] == '-' or row['fault'] in faults, row


def test_every_program_of_the_corpus_is_run():
    named = {row['program'] for row in E.read_rows(L.LEDGER)}
    on_disk = {f'tests/int64_limits/{p.name}' for p in (ROOT / 'tests' / 'int64_limits').iterdir()
               if p.suffix in ('.mb', '.mlir')}
    assert on_disk <= named, sorted(on_disk - named)
