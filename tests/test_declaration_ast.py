"""The author declaration gate finds every header written against the author API, however it includes it."""

import pytest

import check_declaration_ast as gate


@pytest.fixture
def author_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, 'ROOT', tmp_path)
    rules = tmp_path / 'compiler' / 'lib' / 'Normalize' / 'Rules'
    rules.mkdir(parents=True)
    return tmp_path, rules


RULE = ('namespace marble::declaration {\n'
        'struct Example final : Rule<"example"> {\n'
        '  Matched<Formula> value;\n'
        '  Pattern lhs() const { return entry_comprehension(value); }\n'
        '  Formula rhs() const { return value; }\n'
        '  Condition when() const { return true; }\n'
        '};\n'
        '}\n')


@pytest.mark.parametrize('include', ['Normalize/Declarations/Rule.h', 'SharedAuthorAPI.h', 'Shared/Nested.h'])
def test_a_header_including_the_author_api_through_its_own_header_is_checked(author_tree, include):
    root, rules = author_tree
    (root / 'compiler' / 'lib' / 'SharedAuthorAPI.h').write_text('#include "Normalize/Declarations/Rule.h"\n')
    (root / 'compiler' / 'lib' / 'Shared').mkdir()
    (root / 'compiler' / 'lib' / 'Shared' / 'Nested.h').write_text('#include "../SharedAuthorAPI.h"\n')
    header = rules / 'Example.h'
    header.write_text(f'#include "{include}"\n{RULE}')
    assert header in list(gate.author_headers())


def test_a_registered_header_outside_the_rule_folders_is_checked(author_tree):
    root, _ = author_tree
    elsewhere = root / 'compiler' / 'lib' / 'Elsewhere'
    elsewhere.mkdir()
    (elsewhere / 'Example.h').write_text(f'#include "Normalize/Declarations/Rule.h"\n{RULE}')
    (root / 'compiler' / 'lib' / 'Normalize' / 'ReductionRules.h').write_text(
        '#include "Elsewhere/Example.h"\nusing ReductionRules = RuleList<Example>;\n')
    assert (elsewhere / 'Example.h').resolve() in list(gate.author_headers())


def test_a_header_reaching_the_author_api_only_through_the_compiler_is_not_an_author_header(author_tree):
    root, rules = author_tree
    adapter = root / 'compiler' / 'lib' / 'Normalize' / 'RuleAdapter.h'
    adapter.write_text('#include "Normalize/Declarations/Rule.h"\n')
    (rules / 'Older.h').write_text('#include "Normalize/RuleAdapter.h"\nstruct Older {};\n')
    (rules / 'Other.h').write_text('#include "Normalize/Rules/Older.h"\nstruct Other {};\n')
    assert [path.name for path in gate.author_headers()] == [gate.EXAMPLES.name]


# The circuit vocabulary: a construction's circuit() calls only CircuitWords.h's verbs, the nouns' words and its own
# members; Prepared holds only the nouns. Class test over generated headers: every verb alone passes; each kind of
# finding (a family word, a word outside the vocabulary, a non-noun in Prepared, a string, an EntryPattern lhs) is
# found, and a ledger row no header has any more is stale.
def construction(circuit_body, prepared='Formula coefficient;', lhs='Pattern lhs() const { return identity(); }'):
    return ('namespace marble::declaration {\n'
            'struct Example : Construction<{.family = "diagonal", .name = "example"}> {\n'
            f'  struct Prepared {{ {prepared} }};\n'
            f'  [[nodiscard]] {lhs}\n'
            '  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {\n'
            f'    {circuit_body}\n'
            '  }\n'
            '  [[nodiscard]] static Circuit helper(Qubits q) { return h(q); }\n'
            '};\n'
            '}\n')


def vocabulary_rows(text, tmp_path):
    header = tmp_path / 'Example.h'
    header.write_text(text)
    verbs, nouns = gate.vocabulary_words()
    return gate.vocabulary_findings(header, verbs, nouns)


@pytest.mark.parametrize('body', [
    'return sequence({postselect(row.in(row.range())), phase(arg(prepared.coefficient))});',
    'return with_fresh_qubits(1, [&](Qubits flag) { return sequence({compute(row.qubits() >= 3, flag), '
    'postselect_zero(flag)}); });',
    'return for_each_value_of(row.qubits(), [&](Index x) { return rotate_y(column.qubits().bit(0), acos(x)); });',
    'return compute_use_uncompute(add(row.qubits(), 1), helper(column.qubits().highest(2)));',
    'return alternatives({h(row.qubits()), circuit_of(Matrix(), joined({row.qubits(), column.qubits()}))});',
])
def test_a_circuit_in_the_verbs_has_no_finding(tmp_path, body):
    assert vocabulary_rows(construction(body), tmp_path) == []


@pytest.mark.parametrize('body, prepared, lhs, kind', [
    ('return phase_on_binary_weights(prepared.coefficient);', 'Formula coefficient;', None, 'not a verb'),
    ('return apply_phase_of(prepared.coefficient);', 'Formula coefficient;', None, 'outside the vocabulary'),
    ('return h(row.qubits());', 'math::XId samples;', None, 'Prepared holds only'),
    ('return h(row.qubits());', 'std::vector<ChildCircuit> values;', None, 'Prepared holds only'),
    ('return h(row.qubits());', 'Circuit basis;', None, 'selection supplies'),
    ('return steps(prepared.coefficient, "table ⊗ uniform");', 'Formula coefficient;', None, 'string'),
    ('return h(row.qubits());', 'Formula coefficient;', 'EntryPattern lhs() const { return diagonal_entries(); }',
     'family enumerator'),
    ('return detail::sequenceOf<Circuit>({}, {});', 'Formula coefficient;', None, 'not a verb'),
])
def test_each_kind_of_finding_is_found(tmp_path, body, prepared, lhs, kind):
    text = construction(body, prepared, lhs) if lhs else construction(body, prepared)
    rows = vocabulary_rows(text, tmp_path)
    assert any(kind in row[3] for row in rows), rows


def test_a_ledger_row_no_header_has_is_stale(tmp_path, monkeypatch, capsys):
    construct = tmp_path / 'compiler' / 'lib' / 'Construct'
    construct.mkdir(parents=True)
    (construct / 'Example.h').write_text(construction('return h(row.qubits());'))
    ledger = tmp_path / 'ledger.tsv'
    ledger.write_text('header\tmember\tname\tkind\tline\nExample.h\tcircuit\tgone_word\tx\t1\n')
    monkeypatch.setattr(gate, 'VOCABULARY_LEDGER', ledger)
    monkeypatch.setattr(gate, 'ROOT', tmp_path)
    monkeypatch.setattr(gate, 'construction_headers', lambda: [construct / 'Example.h'])
    assert gate.check_vocabulary(None) == 1
    assert 'stale row' in capsys.readouterr().err


# A Prepared may hold a struct of nouns declared in the header or in the framework's term headers (its members nouns,
# lists of nouns or such structs, decided again for each); anything else inside such a struct is a finding at the
# Prepared member that holds it, however deep (the planted bad headers).
NOUN_STRUCTS = ('struct Track { std::vector<Index> column; Formula image; // a comment; with a semicolon\n'
                '  Range check; };\n'
                'struct Row { Range extent; std::vector<Track> tracks; };\n')


def construction_with_structs(structs, prepared):
    return construction('return h(row.qubits());', prepared).replace(
        'namespace marble::declaration {\n', 'namespace marble::declaration {\n' + structs, 1)


@pytest.mark.parametrize('prepared', ['std::vector<Row> rows;', 'Track track; Formula coefficient;'])
def test_a_struct_of_nouns_in_prepared_has_no_finding(tmp_path, prepared):
    assert vocabulary_rows(construction_with_structs(NOUN_STRUCTS, prepared), tmp_path) == []


@pytest.mark.parametrize('structs', [
    NOUN_STRUCTS.replace('Range check;', 'math::XId check;'),            # a non-noun member
    NOUN_STRUCTS.replace('Range check;', 'std::size_t check;'),          # a position: the framework's alone
    NOUN_STRUCTS.replace('Range check;', 'std::vector<ChildCircuit> c;'),
    NOUN_STRUCTS.replace('Range check;', 'Circuit check;'),
    NOUN_STRUCTS.replace('Range check;', 'Range check() const { return {}; }'),  # a member function
    NOUN_STRUCTS.replace('std::vector<Track> tracks;', 'std::vector<Missing> tracks;'),  # a struct declared nowhere
    NOUN_STRUCTS + 'struct Loop { std::vector<Loop> inner; };\n',
])
def test_a_struct_with_a_non_noun_member_in_prepared_is_found(tmp_path, structs):
    prepared = 'std::vector<Loop> loops;' if 'Loop' in structs else 'std::vector<Row> rows;'
    rows = vocabulary_rows(construction_with_structs(structs, prepared), tmp_path)
    assert any('Prepared holds only' in row[3] for row in rows), rows


def test_a_framework_struct_may_hold_a_position(tmp_path, monkeypatch):
    construct = tmp_path / 'compiler' / 'lib' / 'Construct'
    construct.mkdir(parents=True)
    (construct / 'ExampleTerms.h').write_text('struct Row { Range extent; std::vector<Index> tracks; std::size_t host; };')
    (construct / 'MatrixFacts.h').write_text('struct MatrixFacts { Formula isometry; std::vector<Formula> row_sum; };')
    monkeypatch.setattr(gate, 'ROOT', tmp_path)
    prepared = 'std::vector<Row> rows; MatrixFacts facts;'
    assert vocabulary_rows(construction('return h(row.qubits());', prepared), tmp_path) == []
    (construct / 'ExampleTerms.h').write_text('struct Row { Range extent; std::vector<Index> tracks; long host; };')
    rows = vocabulary_rows(construction('return h(row.qubits());', prepared), tmp_path)
    assert any('Prepared holds only' in row[3] for row in rows), rows


# The reading side: when() and a header's helpers call general readers and at most
# one reader of the family's own, and name no internal. Class test over generated headers: general words pass, one
# family word passes, two are each a finding, each kind of internal is found, a word two headers call is general,
# and a ledger row no header has any more is stale.
def reading_header(when_body, name='Example', helpers=''):
    return ('namespace marble::declaration {\n'
            f'{helpers}'
            f'struct {name} : Construction<{{.family = "diagonal", .name = "example"}}> {{\n'
            '  Matched<Formula> weight;\n'
            '  struct Prepared { Formula coefficient; };\n'
            '  [[nodiscard]] Pattern lhs() const { return diagonal_with_entry(weight, row.range()); }\n'
            '  [[nodiscard]] Accepted<Prepared> when() const {\n'
            f'    {when_body}\n'
            '  }\n'
            '  [[nodiscard]] Circuit circuit(const Prepared &prepared) const { return phase(arg(prepared.coefficient)); }\n'
            '};\n'
            '}\n')


def reader_rows(tmp_path, *texts):
    paths = []
    for position, text in enumerate(texts):
        paths.append(tmp_path / f'Example{position}.h')
        paths[-1].write_text(text)
    return gate.reader_findings(paths, gate.general_reader_words())


@pytest.mark.parametrize('body', [
    'return accept_if(has_fixed_size(diagonal_with_entry(weight, row.range())), Prepared{.coefficient = weight});',
    'const auto bound = magnitude_bound(weight);\n'
    '    return accept_if(coordinates_read_by(weight).has_value(), Prepared{.coefficient = bound});',
    'return accept_if(my_family_reader(weight).has_value(), Prepared{.coefficient = weight});',  # one of its own
])
def test_a_reading_side_in_general_readers_has_no_finding(tmp_path, body):
    assert reader_rows(tmp_path, reading_header(body)) == []


@pytest.mark.parametrize('body, name, kind', [
    ('return accept_if(first_family_reader(weight) && second_family_reader(weight), Prepared{.coefficient = weight});',
     'second_family_reader', 'one family reader at most'),
    ('const math::XId value = read_it(weight);\n    return Prepared{.coefficient = weight};', 'math::XId', 'internal'),
    ('return Prepared{.coefficient = Formula(static_cast<int>(3))};', 'static_cast', 'internal'),
    ('auto &exact = readers(weight);\n    return Prepared{.coefficient = wrap(exact.mul(1, 2))};', 'exact.mul',
     'internal'),
    ('return Prepared{.coefficient = detail::formulaOf(weight)};', 'detail::formulaOf', 'internal'),
])
def test_each_kind_of_reading_side_finding_is_found(tmp_path, body, name, kind):
    rows = reader_rows(tmp_path, reading_header(body))
    assert any(row[2] == name and kind in row[3] for row in rows), rows


def test_a_word_two_headers_call_is_general(tmp_path):
    body = 'return accept_if(shared_reader(weight) && {}(weight), Prepared{{.coefficient = weight}});'
    rows = reader_rows(tmp_path, reading_header(body.format('first_own'), 'First'),
                       reading_header(body.format('second_own'), 'Second'))
    assert rows == []
    alone = reader_rows(tmp_path, reading_header(body.format('first_own'), 'First'))
    assert {row[2] for row in alone} == {'shared_reader', 'first_own'}


def test_the_word_lhs_names_the_entry_by_is_no_reader_of_when(tmp_path):
    # lhs() says what is matched; one word of the family's own there beside one reader in when() is no finding, and
    # an internal in lhs() still is.
    own_pattern = reading_header('return accept_if(my_family_reader(weight).has_value(), Prepared{.coefficient = weight});')
    own_pattern = own_pattern.replace('return diagonal_with_entry(weight, row.range());', 'return my_entry_shape();')
    assert reader_rows(tmp_path, own_pattern) == []
    two_readers = own_pattern.replace('my_family_reader(weight).has_value()',
                                      'my_family_reader(weight).has_value() && another_of_mine(weight)')
    assert {row[2] for row in reader_rows(tmp_path, two_readers)} == {'my_family_reader', 'another_of_mine'}
    internal = own_pattern.replace('return my_entry_shape();', 'return my_entry_shape(math::Integer(2));')
    assert any(row[2] == 'math::Integer' and 'internal' in row[3] for row in reader_rows(tmp_path, internal))


def test_a_helper_outside_the_construction_is_read_with_it(tmp_path):
    helper = ('[[nodiscard]] inline Formula helper(Formula weight) {\n'
              '  return one_family_word(weight) + another_family_word(weight);\n'
              '}\n')
    rows = reader_rows(tmp_path, reading_header('return Prepared{.coefficient = helper(weight)};', helpers=helper))
    assert {row[2] for row in rows} >= {'one_family_word', 'another_family_word'}


def test_a_reader_ledger_row_no_header_has_is_stale(tmp_path, monkeypatch, capsys):
    construct = tmp_path / 'compiler' / 'lib' / 'Construct'
    construct.mkdir(parents=True)
    (construct / 'Example.h').write_text(reading_header('return Prepared{.coefficient = weight};'))
    ledger = tmp_path / 'ledger.tsv'
    ledger.write_text('header\tconstruction\tname\tkind\tline\nExample.h\tExample\tgone_word\tx\t1\n')
    monkeypatch.setattr(gate, 'READER_LEDGER', ledger)
    monkeypatch.setattr(gate, 'ROOT', tmp_path)
    monkeypatch.setattr(gate, 'construction_headers', lambda: [construct / 'Example.h'])
    assert gate.check_readers(None) == 1
    assert 'stale row' in capsys.readouterr().err
